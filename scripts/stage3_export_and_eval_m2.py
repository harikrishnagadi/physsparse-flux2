"""Stage 3: Export trained EdgeProp-ANE to CoreML (.mlpackage, CPU_AND_NE) and run full Apple M2
speed + quality evaluation against Zero-Shot RAFT Warp and FLUX.2 SparseEdit-MPP Teacher on:
  1. Held-out DAVIS-2017 validation sequences (never seen in training)
  2. Real out-of-distribution user webcam pose jump (FLUX.2 red-hair keyframe -> new pose)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
from edgeprop_model import EdgePropSystem


class ExportableEdgeProp(torch.nn.Module):
    """Thin wrapper returning only e_hat for clean CoreML ANE inference."""

    def __init__(self, prop):
        super().__init__()
        self.prop = prop

    def forward(self, frame_in, style):
        e_hat, _ = self.prop(frame_in, style)
        return e_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "results" / "train_m2" / "edgeprop_best.pt"))
    ap.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "flux2_davis_dataset"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "eval_m2"))
    ap.add_argument("--size", type=int, default=384)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_ch = ckpt["args"].get("base_ch", 64)

    system = EdgePropSystem(base_ch=base_ch, style_dim=256).eval()
    system.load_state_dict(ckpt["model"])

    # 1. Export per-frame EdgePropUNetS2D to CoreML ANE (.mlpackage, FP16, CPU_AND_NE)
    print("[export] Exporting EdgePropUNetS2D -> CoreML ANE (.mlpackage)...", flush=True)
    wrapper = ExportableEdgeProp(system.prop).eval()
    x_ex = torch.rand(1, 8, args.size, args.size)
    s_ex = torch.randn(1, 256)
    ep = torch.export.export(wrapper, (x_ex, s_ex)).run_decompositions({})
    ml = ct.convert(
        ep,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        inputs=[
            ct.TensorType("frame_in", shape=(1, 8, args.size, args.size), dtype=np.float16),
            ct.TensorType("style", shape=(1, 256), dtype=np.float16),
        ],
    )
    ml_path = out_dir / f"edgeprop_ane_{args.size}.mlpackage"
    ml.save(str(ml_path))
    print(f"[export] Saved {ml_path}", flush=True)

    # Verify numerical parity between PyTorch FP32 and CoreML ANE FP16
    with torch.no_grad():
        pt_out = wrapper(x_ex, s_ex).numpy()
    ane_dict = ml.predict({"frame_in": x_ex.numpy().astype(np.float16), "style": s_ex.numpy().astype(np.float16)})
    ane_key = next(iter(ane_dict.keys()))
    ane_out = ane_dict[ane_key].astype(np.float32)
    max_err = float(np.max(np.abs(pt_out - ane_out)))
    mae_err = float(np.mean(np.abs(pt_out - ane_out)))
    print(f"[parity] PyTorch FP32 vs CoreML ANE FP16: MAE={mae_err:.5f}, MaxErr={max_err:.5f}", flush=True)

    # 2. Benchmark real Apple M2 end-to-end latency (RAFT-Small GPU + EdgeProp CoreML ANE)
    device = torch.device("mps")
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    style_enc = system.style_enc.to(device).eval()

    # Warmup ANE + RAFT
    for _ in range(5):
        _ = ml.predict({"frame_in": x_ex.numpy().astype(np.float16), "style": s_ex.numpy().astype(np.float16)})
    ts = time.perf_counter()
    for _ in range(30):
        _ = ml.predict({"frame_in": x_ex.numpy().astype(np.float16), "style": s_ex.numpy().astype(np.float16)})
    ane_ms = (time.perf_counter() - ts) * 1000.0 / 30.0

    yy, xx = torch.meshgrid(
        torch.arange(args.size, device=device, dtype=torch.float32),
        torch.arange(args.size, device=device, dtype=torch.float32),
        indexing="ij",
    )

    @torch.no_grad()
    def propagate_frame(i0_t, e0_t, m0_t, style_np, it_t, flow_sz=192, flow_iters=4, use_fb=False):
        t0 = time.perf_counter()
        i0_r = F.interpolate(i0_t * 2.0 - 1.0, size=(flow_sz, flow_sz), mode="bilinear", align_corners=False)
        it_r = F.interpolate(it_t * 2.0 - 1.0, size=(flow_sz, flow_sz), mode="bilinear", align_corners=False)
        f_t20 = raft(it_r, i0_r, num_flow_updates=flow_iters)[-1]
        f_up = F.interpolate(f_t20, size=(args.size, args.size), mode="bilinear", align_corners=False) * (args.size / float(flow_sz))
        grid = torch.stack(
            [(xx + f_up[0, 0]) / ((args.size - 1) / 2.0) - 1.0,
             (yy + f_up[0, 1]) / ((args.size - 1) / 2.0) - 1.0],
            dim=-1,
        ).unsqueeze(0)
        if use_fb:
            f_02t = raft(i0_r, it_r, num_flow_updates=flow_iters)[-1]
            f_rev = F.interpolate(f_02t, size=(args.size, args.size), mode="bilinear", align_corners=False) * (args.size / float(flow_sz))
            w_rev = F.grid_sample(f_rev, grid, mode="bilinear", padding_mode="border", align_corners=True)
            fb_conf = torch.clamp(1.0 - (torch.norm(f_up + w_rev, dim=1, keepdim=True) - 2.0) / 8.0, 0.0, 1.0)
        else:
            # Fast single-pass photometric warp confidence (saves 2nd RAFT pass -> ~2x faster!)
            w_i0 = F.grid_sample(i0_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
            photo_err = torch.norm(w_i0 - it_t, dim=1, keepdim=True)
            fb_conf = torch.clamp(1.0 - (photo_err - 0.12) / 0.25, 0.0, 1.0)
        w_e0 = F.grid_sample(e0_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        w_m0 = F.grid_sample(m0_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        frame_in = torch.cat([it_t, w_e0, w_m0, fb_conf], dim=1)
        torch.mps.synchronize()
        flow_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        out_np = ml.predict({"frame_in": frame_in.cpu().numpy().astype(np.float16), "style": style_np})[ane_key].astype(np.float32)
        prop_ms = (time.perf_counter() - t1) * 1000.0
        warp_np = (it_t * (1.0 - w_m0) + w_e0 * w_m0).clamp(0.0, 1.0).cpu().numpy()
        return out_np, warp_np, flow_ms, prop_ms

    # 3. Evaluate on held-out DAVIS validation clips + time real end-to-end FPS
    manifest = json.loads((Path(args.data_dir) / "manifest.json").read_text())
    val_clips = [c for c in manifest["clips"] if c["split"] == "val"]

    def load_t(p):
        im = Image.open(p).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    all_flow_ms, all_ane_ms, all_tot_ms = [], [], []
    psnr_w, psnr_o, bg_w, bg_o, ed_w, ed_o = [], [], [], [], [], []

    for clip in val_clips:
        i0 = load_t(clip["src"][0])
        e0 = load_t(clip["ed"][0])
        m0 = F.avg_pool2d(torch.clamp((torch.norm(e0 - i0, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
        with torch.no_grad():
            style_np = style_enc(i0, e0, m0).cpu().numpy().astype(np.float16)

        # Warmup once
        _ = propagate_frame(i0, e0, m0, style_np, load_t(clip["src"][1]))
        vis_cols = []
        for k in range(1, len(clip["src"])):
            it = load_t(clip["src"][k])
            et = load_t(clip["ed"][k])
            mt = F.avg_pool2d(torch.clamp((torch.norm(et - it, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
            out_np, warp_np, f_ms, p_ms = propagate_frame(i0, e0, m0, style_np, it)
            all_flow_ms.append(f_ms); all_ane_ms.append(p_ms); all_tot_ms.append(f_ms + p_ms)

            et_np = et.cpu().numpy()
            it_np = it.cpu().numpy()
            mt_np = mt.cpu().numpy()
            bg = (mt_np < 0.15).astype(np.float32)
            ed = (mt_np >= 0.15).astype(np.float32)

            def _psnr(a, b, m=None):
                d = (a - b) ** 2
                mse = float((d * m).sum() / (m.sum() * 3.0)) if (m is not None and m.sum() > 10) else float(d.mean())
                return 10.0 * np.log10(1.0 / max(mse, 1e-8))

            psnr_w.append(_psnr(warp_np, et_np)); psnr_o.append(_psnr(out_np, et_np))
            bg_w.append(_psnr(warp_np, it_np, bg)); bg_o.append(_psnr(out_np, it_np, bg))
            if ed.sum() > 10:
                ed_w.append(float((np.abs(warp_np - et_np) * ed).sum() / (ed.sum() * 3.0)))
                ed_o.append(float((np.abs(out_np - et_np) * ed).sum() / (ed.sum() * 3.0)))
            vis_cols.append((k, it_np[0], et_np[0], warp_np[0], out_np[0]))

        # Save clip visual comparison grid
        SZ, PAD = 256, 26
        grid = Image.new("RGB", (SZ * 4, (SZ + PAD) * len(vis_cols)), (14, 17, 24))
        draw = ImageDraw.Draw(grid)
        def np2pil(a):
            return Image.fromarray((np.clip(a, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for r_i, (k, it_a, et_a, w_a, o_a) in enumerate(vis_cols):
            y0 = r_i * (SZ + PAD)
            for c_i, (lbl, arr) in enumerate([
                (f"Live Frame f{k}", it_a),
                ("FLUX.2 Teacher (0.09 FPS)", et_a),
                ("Zero-Shot RAFT Warp", w_a),
                (f"KeyProp-Edge ANE ({1000/np.mean(all_tot_ms):.1f} FPS)", o_a),
            ]):
                draw.text((c_i * SZ + 6, y0 + 6), lbl, fill=(225, 245, 255))
                grid.paste(np2pil(arr), (c_i * SZ, y0 + PAD))
        grid.save(out_dir / f"val_ane_{clip['name']}.jpg", quality=92)

    # 4. Also test OOD real user webcam pose jump (red hair keyframe -> zoomed-out live frame)!
    k_in_p = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_in_1797422293_30d2cc.png")
    k_ed_p = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_1797422293_808a3c.png")
    ss_p = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/.user_uploaded/media_1797423355349_3e8eef73.jpg")
    if k_in_p.exists() and k_ed_p.exists() and ss_p.exists():
        ss = Image.open(ss_p).convert("RGB")
        W, H = ss.size
        arr = np.array(ss)
        sub = arr[int(H*0.27):int(H*0.80), int(W*0.28):int(W*0.62)]
        bright = sub.mean(axis=2) > 70
        ys, xs = np.where(bright.any(axis=1))[0], np.where(bright.any(axis=0))[0]
        y0, y1 = int(H*0.27) + int(ys[0]) + 4, int(H*0.27) + int(ys[-1]) - 4
        x0, x1 = int(W*0.28) + int(xs[0]) + 4, int(W*0.28) + int(xs[-1]) - 4
        side = min(y1 - y0, x1 - x0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        f1 = ss.crop((cx - side//2, cy - side//2, cx - side//2 + side, cy - side//2 + side)).resize((args.size, args.size), Image.LANCZOS)
        i0 = load_t(k_in_p)
        e0 = load_t(k_ed_p)
        m0 = F.avg_pool2d(torch.clamp((torch.norm(e0 - i0, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
        it = torch.from_numpy(np.asarray(f1, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            style_np = style_enc(i0, e0, m0).cpu().numpy().astype(np.float16)
        out_np, warp_np, f_ms, p_ms = propagate_frame(i0, e0, m0, style_np, it, flow_sz=256, flow_iters=6, use_fb=True)
        SZ, PAD = 384, 30
        pg = Image.new("RGB", (SZ * 4, SZ + PAD), (14, 17, 24))
        dr = ImageDraw.Draw(pg)
        def np2p(a):
            return Image.fromarray((np.clip(a, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for i, (lbl, im_p) in enumerate([
            ("Keyframe E0 (FLUX.2)", Image.open(k_ed_p).convert("RGB").resize((SZ, SZ))),
            ("New Live Webcam Pose", f1),
            ("Zero-Shot RAFT Warp", np2p(warp_np[0])),
            (f"KeyProp-Edge ANE ({1000/(f_ms+p_ms):.1f} FPS)", np2p(out_np[0])),
        ]):
            dr.text((i * SZ + 8, 8), lbl, fill=(225, 245, 255))
            pg.paste(im_p, (i * SZ, PAD))
        pg.save(out_dir / "ood_user_webcam_comparison.jpg", quality=94)

    summary = {
        "ane_only_ms": round(ane_ms, 2),
        "ane_only_fps": round(1000.0 / ane_ms, 1),
        "e2e_flow_ms": round(float(np.mean(all_flow_ms)), 2),
        "e2e_ane_ms": round(float(np.mean(all_ane_ms)), 2),
        "e2e_total_ms": round(float(np.mean(all_tot_ms)), 2),
        "e2e_fps": round(1000.0 / float(np.mean(all_tot_ms)), 1),
        "parity_mae": round(mae_err, 5),
        "val_psnr_warp": round(float(np.mean(psnr_w)), 2),
        "val_psnr_ours": round(float(np.mean(psnr_o)), 2),
        "val_bg_psnr_warp": round(float(np.mean(bg_w)), 2),
        "val_bg_psnr_ours": round(float(np.mean(bg_o)), 2),
        "val_edit_l1_warp": round(float(np.mean(ed_w)), 4),
        "val_edit_l1_ours": round(float(np.mean(ed_o)), 4),
    }
    print("\n=== STAGE 3 CORE-ML ANE EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
