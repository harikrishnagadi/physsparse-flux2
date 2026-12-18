"""30-second 1:1 verification of Vote-Capped Circuit 2 (max 8/20 skips, sorted by Metal-LUT3 integer votes)
across lucia (calm), blackswan (moderate), and held-out breakdance (fast motion) in Native M2 FP16."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from PIL import Image, ImageDraw

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/scripts")
sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/lop3_router")
from test_flux2_temporal_sparse_anchor import (
    BidirectionalRefKVCache, SparseDoubleRefKVProcessor, SparseSingleRefKVProcessor,
    compute_video_metrics, load_davis_frames,
)
from test_flux2_roi_v2_multiclip import extract_fg_anchor_kv
from test_sparse_s0_and_block_skip import BlockSkipController, psnr_pil, run_roi_frame_experiment
from train_lop3_block_skipper import encode_block_skip_features_32bit, run_circuit2_metal

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
OUT = ROOT / "lop3_router/runs/router_v1"
ART = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")
PROTECTED = {0, 5, 17, 18, 19}

def select_safe_skips(votes_20: np.ndarray, tau: int, max_skips: int = 8) -> set[int]:
    cands = [(int(votes_20[b]), b) for b in range(20) if int(votes_20[b]) >= tau and b not in PROTECTED]
    cands.sort(key=lambda x: (-x[0], x[1]))
    return {b for _, b in cands[:max_skips]}

def main():
    device, dtype = torch.device("mps"), torch.float16
    circuit = json.loads((OUT / "block_skipper_circuit2.json").read_text())
    tau = int(circuit["threshold_int"])
    metal_lib = torch.mps.compile_shader((OUT / "metal_lut3_block_skipper.metal").read_text())

    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))
    blk_ctrl = BlockSkipController(); blk_ctrl.install(transformer)
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
    eps_full = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    clips = [
        ("lucia",      "prompt_trim_lucia.pt",      (80, 128, 208, 336), 60),
        ("blackswan",  "prompt_trim_blackswan.pt",  (96, 112, 288, 304), 80),
        ("breakdance", "prompt_trim_breakdance.pt", (0,  64,  384, 352), 144),
    ]
    rows, summary = [], {}
    for cname, pfile, box, k_act in clips:
        frames = load_davis_frames(ROOT / f"data/DAVIS/JPEGImages/480p/{cname}", num_frames=10, stride=2, size=384)
        pc = torch.load(ROOT / f"results/flux2_roi_v2_multiclip/{pfile}", map_location="cpu", weights_only=False)
        emb, tid = pc["emb"].to(device, dtype), pc["tid"].to(device)
        anc0, _, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[0], (0, 0, 384, 384), emb, tid, eps_full, device, dtype, num_steps=4, k_act=128)
        fg_kv, _, _, _ = extract_fg_anchor_kv(transformer, vae, kv_cache, anc0, frames[0], emb, tid, device, dtype)

        roi_frac = ((box[2]-box[0])*(box[3]-box[1])) / (384.0*384.0)
        outs_full, outs_st, outs_cap = [anc0], [anc0], [anc0]
        d_full, d_st, d_cap, skips = [], [], [], []
        for t in range(1, len(frames)):
            cur = np.asarray(frames[t].crop(box), dtype=np.float32) / 255.0
            prv = np.asarray(frames[t-1].crop(box), dtype=np.float32) / 255.0
            diff = np.abs(cur - prv).mean(axis=-1)
            mm, mp = float(diff.mean()), float(np.percentile(diff, 90))
            v0m = float(np.clip(0.55 + 6.5 * mm + 0.15 * roi_frac, 0.4, 2.0))
            v0p = float(np.clip(1.00 + 8.0 * mp + 0.25 * roi_frac, 0.8, 3.0))
            sh1 = float(np.clip(0.25 + 5.0 * mm + 2.0 * mp, 0.2, 1.5))
            feats = np.stack([encode_block_skip_features_32bit(mm, mp, v0m, v0p, roi_frac, sh1, b) for b in range(20)])
            votes = run_circuit2_metal(metal_lib, feats, device)
            s_cap = select_safe_skips(votes, tau, max_skips=8)
            skips.append(len(s_cap))

            im0, dt0, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[t], box, emb, tid, eps_full, device, dtype, num_steps=2, k_act=k_act, fg_kv=fg_kv)
            im1, dt1, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[t], box, emb, tid, eps_full, device, dtype, num_steps=2, k_act=k_act, fg_kv=fg_kv, skip_s1_blocks={1,2,3,8,9,10})
            im2, dt2, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[t], box, emb, tid, eps_full, device, dtype, num_steps=2, k_act=k_act, fg_kv=fg_kv, skip_s1_blocks=s_cap)
            outs_full.append(im0); d_full.append(dt0)
            outs_st.append(im1);   d_st.append(dt1)
            outs_cap.append(im2);  d_cap.append(dt2)

        ps_st = round(float(np.mean([psnr_pil(outs_full[i], outs_st[i]) for i in range(1, 10)])), 2)
        ps_cap = round(float(np.mean([psnr_pil(outs_full[i], outs_cap[i]) for i in range(1, 10)])), 2)
        m_cap = compute_video_metrics(frames, outs_cap)
        res = {
            "full20_fp16_dit_s": round(float(np.median(d_full)), 3),
            "static6_fp16_dit_s": round(float(np.median(d_st)), 3),
            "static6_psnr_db": ps_st,
            "capped_circuit2_dit_s": round(float(np.median(d_cap)), 3),
            "capped_circuit2_psnr_db": ps_cap,
            "capped_circuit2_avg_skips": round(float(np.mean(skips)), 2),
            "bg_psnr_db": m_cap["bg_lock_psnr_db"],
            "flicker": m_cap["temporal_flicker_l1"],
            "speedup_vs_dense_bf16": round(28.34 / max(float(np.median(d_cap)), 1e-6), 2),
        }
        summary[cname] = res
        print(f"[{cname:10s}] Full20={res['full20_fp16_dit_s']:.3f}s | Static6={res['static6_fp16_dit_s']:.3f}s ({ps_st}dB) | Capped-Circuit2 ({res['capped_circuit2_avg_skips']:.1f}/20)={res['capped_circuit2_dit_s']:.3f}s ({ps_cap}dB, {res['speedup_vs_dense_bf16']}x vs Dense!)", flush=True)
        rows.append((cname, box, outs_full[5], outs_st[5], outs_cap[5], res))

    cw, ch = 224, 224
    strip = Image.new("RGB", (cw * 3 + 8, (ch + 30) * len(rows)), (12, 16, 26))
    dr = ImageDraw.Draw(strip)
    for r_i, (cname, box, i0, i1, i2, res) in enumerate(rows):
        y0 = r_i * (ch + 30)
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        x0 = max(0, min(384 - cw, cx - cw // 2))
        yc = max(0, min(384 - ch, cy - ch // 2))
        cbox = (x0, yc, x0 + cw, yc + ch)
        lbls = [
            f"{cname} Full20 FP16 ({res['full20_fp16_dit_s']:.2f}s)",
            f"Static6 ({res['static6_fp16_dit_s']:.2f}s, {res['static6_psnr_db']}dB)",
            f"Capped-C2 ({res['capped_circuit2_avg_skips']:.1f}blk, {res['capped_circuit2_dit_s']:.2f}s, {res['capped_circuit2_psnr_db']}dB)",
        ]
        for j, (im_j, lb) in enumerate(zip([i0, i1, i2], lbls)):
            dr.text((j*(cw+4)+4, y0+6), lb, fill=(120,245,185) if j==2 else (230,238,250))
            strip.paste(im_j.crop(cbox), (j*(cw+4), y0+30))
    p = OUT / "closeup_track2_circuit2_capped8.png"
    strip.save(p); strip.save(ART / p.name)
    (OUT / "track2_circuit2_capped8_results.json").write_text(json.dumps(summary, indent=2))
    print("Saved ->", p, flush=True)

if __name__ == "__main__":
    main()
