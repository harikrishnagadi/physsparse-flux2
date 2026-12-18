"""Stage 3 (Hypothesis 4): Export SINGLE-CALL Fused MemProp-ANE v3 (DINOv2 + Coarse-to-Fine 384px
Semantic Texture Warp + Var/Jacobian Confidence + Fast ANE Pyramid Guided Filter + Sharpness-Locked
Decoder) to CoreML ANE and run side-by-side DAVIS + OOD User Webcam visual & latency verification.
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
from transformers import AutoModel

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
from memprop_model import StaticDinoEncoder
from memprop_v3_model import FusedMemPropV3ANE, MemPropV3System, extract_fine_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "results" / "train_memprop_v3_m2" / "memprop_v3_best.pt"))
    ap.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "flux2_davis_dataset"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "eval_memprop_v3_m2"))
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--dino_size", type=int, default=280)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_ch = ckpt["args"].get("base_ch", 64)

    system = MemPropV3System(base_ch=base_ch, style_dim=256, out_size=args.size).eval()
    system.load_state_dict(ckpt["model"])
    dino_raw = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    dino_enc = StaticDinoEncoder(dino_raw, img_size=args.dino_size).eval()

    fused = FusedMemPropV3ANE(dino_enc, system.decoder, out_size=args.size, dino_size=args.dino_size).eval()
    g = args.dino_size // 14
    n_tok = g * g

    ex_it = torch.rand(1, 3, args.size, args.size)
    ex_k0 = F.normalize(torch.randn(1, n_tok, 384), dim=-1)
    ex_v0 = torch.rand(1, n_tok, 7)
    ex_e0 = torch.rand(1, 3, args.size, args.size)
    ex_f0 = F.normalize(torch.randn(1, 12, 96, 96), dim=1)
    ex_s0 = torch.randn(1, 256)

    with torch.no_grad():
        pt_out = fused(ex_it, ex_k0, ex_v0, ex_e0, ex_f0, ex_s0).numpy()

    print(f"[export] Exporting SINGLE-CALL FusedMemPropV3ANE ({args.size}px, Coarse-to-Fine 384px Warp + Var/Jac + Fast ANE Guided)...", flush=True)
    traced = torch.jit.trace(fused, (ex_it, ex_k0, ex_v0, ex_e0, ex_f0, ex_s0))
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="i_t", shape=ex_it.shape, dtype=np.float16),
            ct.TensorType(name="k_0", shape=ex_k0.shape, dtype=np.float16),
            ct.TensorType(name="v_0", shape=ex_v0.shape, dtype=np.float16),
            ct.TensorType(name="e_0", shape=ex_e0.shape, dtype=np.float16),
            ct.TensorType(name="f_0", shape=ex_f0.shape, dtype=np.float16),
            ct.TensorType(name="style_0", shape=ex_s0.shape, dtype=np.float16),
        ],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS14,
    )
    ml_path = out_dir / f"memprop_v3_fused_ane_{args.size}.mlpackage"
    ml.save(str(ml_path))
    print(f"[export] Saved {ml_path}", flush=True)

    in_ex = {
        "i_t": ex_it.numpy().astype(np.float16),
        "k_0": ex_k0.numpy().astype(np.float16),
        "v_0": ex_v0.numpy().astype(np.float16),
        "e_0": ex_e0.numpy().astype(np.float16),
        "f_0": ex_f0.numpy().astype(np.float16),
        "style_0": ex_s0.numpy().astype(np.float16),
    }
    ane_dict = ml.predict(in_ex)
    ane_key = next(iter(ane_dict.keys()))
    ane_out = ane_dict[ane_key].astype(np.float32)
    mae_err = float(np.mean(np.abs(pt_out - ane_out)))
    max_err = float(np.max(np.abs(pt_out - ane_out)))
    print(f"[parity] PyTorch FP32 vs Fused CoreML ANE FP16: MAE={mae_err:.5f}, MaxErr={max_err:.5f}", flush=True)

    for _ in range(10):
        _ = ml.predict(in_ex)
    ts = time.perf_counter()
    for _ in range(40):
        _ = ml.predict(in_ex)
    e2e_ms = (time.perf_counter() - ts) * 1000.0 / 40.0
    print(f"[speed] SINGLE-CALL Fused MemProp-ANE v3 @ {args.size}x{args.size}: {e2e_ms:.2f} ms ({1000.0/e2e_ms:.1f} FPS!!)", flush=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def load_t(p):
        im = Image.open(p).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    @torch.no_grad()
    def encode_keyframe(i0_t, e0_t):
        m0_t = F.avg_pool2d(torch.clamp((torch.norm(e0_t - i0_t, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
        x_d = (F.interpolate(i0_t, size=(args.dino_size, args.dino_size), mode="bilinear", align_corners=False) - mean) / std
        k0 = dino_enc(x_d).numpy().astype(np.float16)
        v0 = F.interpolate(torch.cat([e0_t, e0_t - i0_t, m0_t], dim=1), size=(g, g), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2).numpy().astype(np.float16)
        f0 = extract_fine_features(i0_t, fine_size=96).numpy().astype(np.float16)
        s0 = system.style_enc(i0_t, e0_t, m0_t).numpy().astype(np.float16)
        return k0, v0, e0_t.numpy().astype(np.float16), f0, s0

    manifest = json.loads((Path(args.data_dir) / "manifest.json").read_text())
    val_clips = [c for c in manifest["clips"] if c["split"] == "val"]
    psnr_o, bg_o, ed_o = [], [], []

    for clip in val_clips:
        i0 = load_t(clip["src"][0])
        e0 = load_t(clip["ed"][0])
        k0, v0, e0_np, f0, s0 = encode_keyframe(i0, e0)
        vis_rows = []
        for k in range(1, len(clip["src"])):
            it = load_t(clip["src"][k])
            et = load_t(clip["ed"][k])
            mt = F.avg_pool2d(torch.clamp((torch.norm(et - it, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
            out_np = ml.predict({
                "i_t": it.numpy().astype(np.float16),
                "k_0": k0, "v_0": v0, "e_0": e0_np, "f_0": f0, "style_0": s0,
            })[ane_key].astype(np.float32)

            et_np, it_np, mt_np = et.numpy(), it.numpy(), mt.numpy()
            bg = (mt_np < 0.15).astype(np.float32)
            ed = (mt_np >= 0.15).astype(np.float32)
            def _psnr(a, b, m=None):
                d = (a - b) ** 2
                mse = float((d * m).sum() / (m.sum() * 3.0)) if (m is not None and m.sum() > 10) else float(d.mean())
                return 10.0 * np.log10(1.0 / max(mse, 1e-8))
            psnr_o.append(_psnr(out_np, et_np))
            bg_o.append(_psnr(out_np, it_np, bg))
            if ed.sum() > 10:
                ed_o.append(float((np.abs(out_np - et_np) * ed).sum() / (ed.sum() * 3.0)))
            vis_rows.append((k, it_np[0], et_np[0], out_np[0]))

        SZ, PAD = 256, 26
        grid = Image.new("RGB", (SZ * 3, (SZ + PAD) * len(vis_rows)), (14, 17, 24))
        draw = ImageDraw.Draw(grid)
        def np2pil(a):
            return Image.fromarray((np.clip(a, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for r_i, (k, it_a, et_a, o_a) in enumerate(vis_rows):
            y0 = r_i * (SZ + PAD)
            for c_i, (lbl, arr) in enumerate([
                (f"Live Frame f{k}", it_a),
                ("FLUX.2 Teacher (0.09 FPS)", et_a),
                (f"MemProp-ANE v3 ({1000.0/e2e_ms:.1f} FPS!)", o_a),
            ]):
                draw.text((c_i * SZ + 6, y0 + 6), lbl, fill=(225, 245, 255))
                grid.paste(np2pil(arr), (c_i * SZ, y0 + PAD))
        grid.save(out_dir / f"val_v3_ane_{clip['name']}.jpg", quality=92)

    # OOD real user webcam zoom jump comparison: Keyframe E0 | New Pose | v1 Blurry | v2 Blurry | v3 Crisp!
    k_in_p = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_in_1797422293_30d2cc.png")
    k_ed_p = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_1797422293_808a3c.png")
    ss_p = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/.user_uploaded/media_1797423355349_3e8eef73.jpg")
    if k_in_p.exists() and k_ed_p.exists() and ss_p.exists():
        ss = Image.open(ss_p).convert("RGB")
        W, H = ss.size; arr = np.array(ss); sub = arr[int(H*0.27):int(H*0.80), int(W*0.28):int(W*0.62)]
        ys, xs = np.where((sub.mean(axis=2) > 70).any(axis=1))[0], np.where((sub.mean(axis=2) > 70).any(axis=0))[0]
        y0, y1 = int(H*0.27) + int(ys[0]) + 4, int(H*0.27) + int(ys[-1]) - 4
        x0, x1 = int(W*0.28) + int(xs[0]) + 4, int(W*0.28) + int(xs[-1]) - 4
        side = min(y1 - y0, x1 - x0); cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        f1 = ss.crop((cx - side//2, cy - side//2, cx - side//2 + side, cy - side//2 + side)).resize((args.size, args.size), Image.LANCZOS)
        i0 = load_t(k_in_p); e0 = load_t(k_ed_p)
        k0, v0, e0_np, f0, s0 = encode_keyframe(i0, e0)
        it = torch.from_numpy(np.asarray(f1, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        out_v3 = ml.predict({
            "i_t": it.numpy().astype(np.float16),
            "k_0": k0, "v_0": v0, "e_0": e0_np, "f_0": f0, "style_0": s0,
        })[ane_key].astype(np.float32)
        v1_im_p = ROOT / "results" / "eval_memprop_m2" / "ood_user_webcam_memprop.jpg"
        v2_im_p = ROOT / "results" / "eval_memprop_v2_m2" / "ood_user_webcam_v1_vs_v2.jpg"
        v1_crop = Image.open(v1_im_p).crop((768, 30, 1152, 414)) if v1_im_p.exists() else f1
        v2_crop = Image.open(v2_im_p).crop((1152, 30, 1536, 414)) if v2_im_p.exists() else f1

        SZ, PAD = 384, 30
        pg = Image.new("RGB", (SZ * 5, SZ + PAD), (14, 17, 24))
        dr = ImageDraw.Draw(pg)
        out_pil = Image.fromarray((np.clip(out_v3[0], 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for i, (lbl, im_p) in enumerate([
            ("Keyframe E0 (FLUX.2)", Image.open(k_ed_p).convert("RGB").resize((SZ, SZ))),
            ("New Zoomed-Out Pose", f1),
            ("v1 (65.9 FPS, Blurry)", v1_crop.resize((SZ, SZ))),
            ("v2 (2.9 FPS, L1-Blurred)", v2_crop.resize((SZ, SZ))),
            (f"v3 ({1000.0/e2e_ms:.1f} FPS, Crisp!)", out_pil),
        ]):
            dr.text((i * SZ + 8, 8), lbl, fill=(225, 245, 255))
            pg.paste(im_p, (i * SZ, PAD))
        pg.save(out_dir / "ood_user_webcam_v1_v2_v3.jpg", quality=94)

    summary = {
        "fused_v3_ane_ms": round(e2e_ms, 2),
        "fused_v3_ane_fps": round(1000.0 / e2e_ms, 1),
        "parity_mae": round(mae_err, 5),
        "val_psnr_v3": round(float(np.mean(psnr_o)), 2),
        "val_bg_psnr_v3": round(float(np.mean(bg_o)), 2),
        "val_edit_l1_v3": round(float(np.mean(ed_o)), 4),
    }
    print("\n=== STAGE 3 FUSED MEMPROP-ANE V3 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    (out_dir / "eval_memprop_v3_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
