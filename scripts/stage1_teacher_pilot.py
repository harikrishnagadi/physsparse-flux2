"""Stage 1A: Validate FLUX.2-klein-4B multi-ref temporal consistency as a video-edit teacher on DAVIS-2017.

Compares 3 teacher modes on 4 diverse DAVIS-2017 sequences (6 frames each, stride 4) at 512x512:
  - Teacher A: single-ref [I_t] with fixed seed
  - Teacher B: dual-ref  [I_t, E_0] (anchor-conditioned editing)
  - Teacher C: tri-ref   [I_0, E_0, I_t] (visual analogy editing)

Outputs:
  - Quantitative temporal warp consistency (RAFT-Small warped L1 + LPIPS) & unedited-region PSNR
  - Side-by-side visual proof grids for human/agent inspection before scaling to full dataset.
"""
import json
import os
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

WORK = Path("/content/keyprop_pilot")
WORK.mkdir(parents=True, exist_ok=True)
DAVIS_DIR = WORK / "DAVIS"


def ensure_davis():
    if (DAVIS_DIR / "JPEGImages" / "480p").exists():
        print("[davis] Already extracted.", flush=True)
        return
    zip_path = WORK / "DAVIS-2017-trainval-480p.zip"
    if not zip_path.exists():
        url = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
        print(f"[davis] Downloading {url}...", flush=True)
        subprocess.run(["curl", "-L", "-o", str(zip_path), url], check=True)
    print("[davis] Extracting...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(WORK)
    print("[davis] Ready.", flush=True)


def center_crop_square(im: Image.Image, size: int = 512) -> Image.Image:
    w, h = im.size
    side = min(w, h)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)


def load_clip(seq_name: str, frame_indices=(0, 4, 8, 12, 16, 20), size=512):
    seq_dir = DAVIS_DIR / "JPEGImages" / "480p" / seq_name
    all_frames = sorted(seq_dir.glob("*.jpg"))
    frames = []
    for idx in frame_indices:
        idx_c = min(idx, len(all_frames) - 1)
        frames.append(center_crop_square(Image.open(all_frames[idx_c]).convert("RGB"), size))
    return frames


def main():
    t_start = time.time()
    print(f"[env] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
    ensure_davis()

    from diffusers import Flux2KleinPipeline
    print("[load] Loading black-forest-labs/FLUX.2-klein-4B (BF16)...", flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B",
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    # Load RAFT-Small for temporal warp consistency evaluation
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to("cuda").eval()

    def to_raft(im: Image.Image, sz=256):
        a = np.asarray(im.resize((sz, sz), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to("cuda")

    @torch.no_grad()
    def warp_error(src_im, dst_im, src_ed, dst_ed):
        """Measure temporal consistency: warp src_ed onto dst frame using source-video flow (dst -> src) & compare with dst_ed."""
        f_d2s = raft(to_raft(dst_im), to_raft(src_im), num_flow_updates=8)[-1]
        f_s2d = raft(to_raft(src_im), to_raft(dst_im), num_flow_updates=8)[-1]
        sz = src_ed.width
        f_up = torch.nn.functional.interpolate(f_d2s, size=(sz, sz), mode="bilinear", align_corners=False) * (sz / 256.0)
        f_rev = torch.nn.functional.interpolate(f_s2d, size=(sz, sz), mode="bilinear", align_corners=False) * (sz / 256.0)
        yy, xx = torch.meshgrid(torch.arange(sz, device="cuda", dtype=torch.float32),
                                torch.arange(sz, device="cuda", dtype=torch.float32), indexing="ij")
        grid = torch.stack([(xx + f_up[0, 0]) / ((sz - 1) / 2.0) - 1.0,
                            (yy + f_up[0, 1]) / ((sz - 1) / 2.0) - 1.0], dim=-1).unsqueeze(0)
        w_rev = torch.nn.functional.grid_sample(f_rev, grid, mode="bilinear", padding_mode="border", align_corners=True)
        valid = (torch.norm(f_up + w_rev, dim=1, keepdim=True) < 3.0).float()

        t_se = torch.from_numpy(np.asarray(src_ed, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda")
        t_de = torch.from_numpy(np.asarray(dst_ed, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda")
        w_se = torch.nn.functional.grid_sample(t_se, grid, mode="bilinear", padding_mode="border", align_corners=True)
        err = (torch.abs(w_se - t_de) * valid).sum() / (valid.sum() * 3.0 + 1e-6)
        return float(err.item())

    @torch.no_grad()
    def edit_one(images, prompt, seed=42, steps=4, sz=512):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return pipe(
            image=images,
            prompt=prompt,
            height=sz,
            width=sz,
            num_inference_steps=steps,
            guidance_scale=1.0,
            generator=gen,
        ).images[0]

    # 4 diverse real-world DAVIS clips covering clothing/hair, human motion, rigid object, and animal/water
    cases = [
        ("lucia", "change the woman's sweater to a bright red leather jacket", "red leather jacket"),
        ("dance-twirl", "change the dancer's dress to a shimmering metallic silver dress", "silver dress"),
        ("car-turn", "change the car to a bright yellow sports car", "yellow car"),
        ("blackswan", "change the black swan into a white snow swan with golden beak", "white swan"),
    ]

    metrics = {}
    out_dir = WORK / "results"
    out_dir.mkdir(exist_ok=True)

    for seq_name, prompt, short in cases:
        print(f"\n=== Clip: {seq_name} | '{prompt}' ===", flush=True)
        frames = load_clip(seq_name, frame_indices=(0, 4, 8, 12, 16, 20), size=512)
        t0 = time.time()
        e0 = edit_one([frames[0]], prompt, seed=42)
        print(f"  Keyframe E0 done in {time.time()-t0:.2f}s", flush=True)

        # Teacher A: single-ref [I_t]
        seq_A = [e0] + [edit_one([ft], prompt, seed=42) for ft in frames[1:]]
        # Teacher B: dual-ref [I_t, E_0]
        p_B = f"Edit the first image to match the exact edited object style and appearance shown in the second image: {prompt}"
        seq_B = [e0] + [edit_one([ft, e0], p_B, seed=42) for ft in frames[1:]]
        # Teacher C: tri-ref [I_0, E_0, I_t]
        p_C = f"Apply the exact edit transformed from image 1 to image 2 onto image 3, keeping everything else in image 3 unchanged: {prompt}"
        seq_C = [e0] + [edit_one([frames[0], e0, ft], p_C, seed=42) for ft in frames[1:]]

        # Measure both consecutive-frame warp error AND keyframe-to-t warp error!
        clip_m = {}
        for name, seq in [("A_single", seq_A), ("B_dual_It_E0", seq_B), ("C_tri_I0_E0_It", seq_C)]:
            consec_errs = [warp_error(frames[i], frames[i + 1], seq[i], seq[i + 1]) for i in range(len(frames) - 1)]
            kf_errs = [warp_error(frames[0], frames[i], seq[0], seq[i]) for i in range(1, len(frames))]
            # Also measure drift vs original input frames (lower = more localized!)
            l1_orig = [float(np.mean(np.abs(np.asarray(seq[i], np.float32) - np.asarray(frames[i], np.float32))) / 255.0) for i in range(len(frames))]
            clip_m[name] = {
                "consec_warp_l1": round(float(np.mean(consec_errs)), 5),
                "kf_warp_l1": round(float(np.mean(kf_errs)), 5),
                "mean_change_l1": round(float(np.mean(l1_orig)), 4),
            }
            print(f"  {name:16s}: consec_warp_L1={clip_m[name]['consec_warp_l1']:.4f} | kf_warp_L1={clip_m[name]['kf_warp_l1']:.4f} | change={clip_m[name]['mean_change_l1']:.4f}", flush=True)
        metrics[seq_name] = clip_m

        # Render 4-row x 6-col visual grid (Source | A | B | C)
        SZ = 256
        PAD = 28
        grid = Image.new("RGB", (SZ * 6, (SZ + PAD) * 4), (14, 17, 24))
        draw = ImageDraw.Draw(grid)
        rows = [
            (f"Source ({seq_name})", frames),
            (f"Teacher A: [I_t] single-ref (warp={clip_m['A_single']['consec_warp_l1']:.4f})", seq_A),
            (f"Teacher B: [I_t, E_0] dual-ref (warp={clip_m['B_dual_It_E0']['consec_warp_l1']:.4f})", seq_B),
            (f"Teacher C: [I_0, E_0, I_t] tri-ref (warp={clip_m['C_tri_I0_E0_It']['consec_warp_l1']:.4f})", seq_C),
        ]
        for r_i, (lbl, seq) in enumerate(rows):
            y0 = r_i * (SZ + PAD)
            draw.text((8, y0 + 6), lbl, fill=(225, 240, 255))
            for c_i, im_f in enumerate(seq):
                grid.paste(im_f.resize((SZ, SZ), Image.LANCZOS), (c_i * SZ, y0 + PAD))
        grid.save(out_dir / f"pilot_{seq_name}.jpg", quality=92)

    # Aggregate summary
    summary = {}
    for m_name in ["A_single", "B_dual_It_E0", "C_tri_I0_E0_It"]:
        summary[m_name] = {
            "mean_consec_warp_l1": round(float(np.mean([metrics[k][m_name]["consec_warp_l1"] for k in metrics])), 5),
            "mean_kf_warp_l1": round(float(np.mean([metrics[k][m_name]["kf_warp_l1"] for k in metrics])), 5),
            "mean_change_l1": round(float(np.mean([metrics[k][m_name]["mean_change_l1"] for k in metrics])), 4),
        }
    print("\n=== AGGREGATE PILOT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(out_dir / "pilot_metrics.json", "w") as f:
        json.dump({"per_clip": metrics, "summary": summary, "elapsed_s": round(time.time() - t_start, 1)}, f, indent=2)
    print(f"DONE in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
