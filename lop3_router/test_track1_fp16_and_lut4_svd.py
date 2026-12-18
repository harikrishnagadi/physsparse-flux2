"""Track 1 ($0 Local M2): Clean Per-Process Apples-to-Apples Silicon & 1:1 Visual Benchmark
on FLUX.2-klein-4B v3 (zero MPS heap fragmentation between variants!):
  --mode bf16     -> v3 BF16 Baseline (~7.4 GB)
  --mode fp16     -> v3 Native Apple M2 FP16 (~7.4 GB)
  --mode nf4      -> v3 Metal 4 MPP NF4-LUT + Rank-32 SVD (~2.48 GB — 3x less RAM!)
  --mode lloyd16  -> v3 Metal 4 MPP Trained Per-Layer Lloyd-Max LUT-16 + Rank-32 SVD (~2.48 GB!)
  --mode merge    -> Computes exact PSNR vs BF16 + saves 1:1 close-up PNG & summary JSON
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from PIL import Image, ImageDraw

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/scripts")
sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/lop3_router")

from test_flux2_temporal_sparse_anchor import (
    BidirectionalRefKVCache,
    SparseDoubleRefKVProcessor,
    SparseSingleRefKVProcessor,
    compute_video_metrics,
    load_davis_frames,
)
from test_flux2_roi_v2_multiclip import extract_fg_anchor_kv
from test_sparse_s0_and_block_skip import (
    BlockSkipController,
    psnr_pil,
    run_roi_frame_experiment,
)
from metal_lut4_linear import load_nf4_binary_into_transformer

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
NF4_PATH = Path("/Volumes/SSD/cpugen/webui/flux_klein_4b_dit.nf4")
OUT = ROOT / "lop3_router/runs/router_v1"
LLOYD_PATH = OUT / "flux_klein_4b_lloyd16.lut4"
ART = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")
TIGHT_BOX = (80, 128, 208, 336)
SKIP_S1 = {1, 2, 3, 8, 9, 10}


def attach_sparse_and_skip(transformer):
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))
    blk_ctrl = BlockSkipController()
    blk_ctrl.install(transformer)
    return kv_cache, blk_ctrl


def run_mode(mode: str):
    device = torch.device("mps")
    dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    frames = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p/lucia", num_frames=10, stride=2, size=384)
    pc = torch.load(ROOT / "results/flux2_roi_v2_multiclip/prompt_trim_lucia.pt", map_location="cpu", weights_only=False)
    emb, tid = pc["emb"].to(device, dtype), pc["tid"].to(device)
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
    eps_full = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    if mode in ("nf4", "lloyd16"):
        # Load on CPU first, swap 100 large layers to Metal4-LUT4+SVD32 directly on MPS so 7.4 GB never hits MPS!
        transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to("cpu").eval()
        bin_path = NF4_PATH if mode == "nf4" else LLOYD_PATH
        load_nf4_binary_into_transformer(transformer, bin_path, device)
        transformer = transformer.to(device)
    else:
        transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()

    kv_cache, blk_ctrl = attach_sparse_and_skip(transformer)
    torch.mps.synchronize()
    mem_gb = torch.mps.current_allocated_memory() / (1024 ** 3)

    anc0, _, _ = run_roi_frame_experiment(
        transformer, vae, kv_cache, blk_ctrl, sched_cfg,
        frames[0], (0, 0, 384, 384), emb, tid, eps_full, device, dtype, num_steps=4, k_act=128,
    )
    fg_kv, _, _, _ = extract_fg_anchor_kv(transformer, vae, kv_cache, anc0, frames[0], emb, tid, device, dtype)

    # Warmup 1 frame
    _ = run_roi_frame_experiment(
        transformer, vae, kv_cache, blk_ctrl, sched_cfg,
        frames[1], TIGHT_BOX, emb, tid, eps_full, device, dtype,
        num_steps=2, k_act=60, fg_kv=fg_kv, skip_s0_blocks=set(), skip_s1_blocks=SKIP_S1,
    )
    torch.mps.synchronize()

    outs = [anc0]
    dits, tots = [], []
    nan_flag = False
    for idx in range(1, len(frames)):
        im_t, ds, ts = run_roi_frame_experiment(
            transformer, vae, kv_cache, blk_ctrl, sched_cfg,
            frames[idx], TIGHT_BOX, emb, tid, eps_full, device, dtype,
            num_steps=2, k_act=60, fg_kv=fg_kv, skip_s0_blocks=set(), skip_s1_blocks=SKIP_S1,
        )
        arr = np.asarray(im_t, dtype=np.float32)
        if not np.isfinite(arr).all() or arr.std() < 1.0:
            nan_flag = True
        outs.append(im_t); dits.append(ds); tots.append(ts)

    m = compute_video_metrics(frames, outs)
    m["m2_dit_s"] = round(float(np.median(dits)), 3)
    m["m2_e2e_s"] = round(float(np.median(tots)), 3)
    m["speedup_vs_dense"] = round(28.34 / max(m["m2_dit_s"], 1e-6), 2)
    m["mps_alloc_gb"] = round(mem_gb, 2)
    m["nan_or_collapse"] = nan_flag

    mode_dir = OUT / f"track1_{mode}"
    mode_dir.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(outs):
        im.save(mode_dir / f"f{i:02d}.png")
    (mode_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    print(
        f"[{mode:8s}] DiT={m['m2_dit_s']:.3f}s | E2E={m['m2_e2e_s']:.3f}s ({m['speedup_vs_dense']:.1f}x vs Dense) "
        f"| RAM={m['mps_alloc_gb']:.2f}GB | BG={m['bg_lock_psnr_db']:.2f}dB | Flicker={m['temporal_flicker_l1']:.4f} | NaN={nan_flag}",
        flush=True,
    )


def merge_results():
    modes = [
        ("bf16",    "1_v3_BF16_8GB"),
        ("fp16",    "2_v3_FP16_8GB"),
        ("nf4",     "3_v3_Metal4_NF4_SVD32"),
        ("lloyd16", "4_v3_Metal4_Lloyd16_SVD32"),
    ]
    lloyd_stats = json.loads((OUT / "lloyd16_build_stats.json").read_text())
    ref_imgs = [Image.open(OUT / "track1_bf16" / f"f{i:02d}.png").convert("RGB") for i in range(10)]
    results, seqs = {}, {}
    for mk, label in modes:
        m = json.loads((OUT / f"track1_{mk}" / "metrics.json").read_text())
        imgs = [Image.open(OUT / f"track1_{mk}" / f"f{i:02d}.png").convert("RGB") for i in range(10)]
        m["psnr_vs_bf16_db"] = 60.0 if mk == "bf16" else round(
            float(np.mean([psnr_pil(ref_imgs[i], imgs[i]) for i in range(1, 10)])), 2
        )
        # Also compute ROI-only PSNR vs BF16 so we measure foreground dress fidelity directly!
        m["roi_psnr_vs_bf16_db"] = 60.0 if mk == "bf16" else round(
            float(np.mean([psnr_pil(ref_imgs[i].crop(TIGHT_BOX), imgs[i].crop(TIGHT_BOX)) for i in range(1, 10)])), 2
        )
        if mk == "lloyd16":
            m["weight_rel_err_nf4"] = lloyd_stats["mean_rel_err_nf4_svd32"]
            m["weight_rel_err_lloyd16"] = lloyd_stats["mean_rel_err_lloyd16_svd32"]
            m["lloyd_vs_nf4_err_reduction_pct"] = lloyd_stats["err_reduction_pct"]
        results[label] = m
        seqs[label] = imgs
        print(
            f"[{label:26s}] DiT={m['m2_dit_s']:.3f}s | E2E={m['m2_e2e_s']:.3f}s ({m['speedup_vs_dense']:.1f}x) "
            f"| RAM={m['mps_alloc_gb']:.2f}GB | Full PSNR={m['psnr_vs_bf16_db']:.2f}dB "
            f"| ROI PSNR={m['roi_psnr_vs_bf16_db']:.2f}dB | BG={m['bg_lock_psnr_db']:.2f}dB",
            flush=True,
        )

    crop_box = (64, 96, 224, 368)
    cw, ch = 160, 272
    cu = Image.new("RGB", (cw * 4 + 12, (ch + 34) * 2), (12, 16, 26))
    dc = ImageDraw.Draw(cu)
    for r_i, fi in enumerate([5, 8]):
        y0 = r_i * (ch + 34)
        for idx, (_, label) in enumerate(modes):
            m = results[label]
            lbl1 = f"{label[:18]} f{fi}"
            lbl2 = f"{m['m2_dit_s']:.2f}s|{m['mps_alloc_gb']:.1f}G|ROI {m['roi_psnr_vs_bf16_db']:.1f}dB"
            dc.text((idx * (cw + 4) + 3, y0 + 2), lbl1, fill=(120, 245, 185) if idx > 0 else (230, 238, 250))
            dc.text((idx * (cw + 4) + 3, y0 + 17), lbl2, fill=(195, 215, 245))
            cu.paste(seqs[label][fi].crop(crop_box), (idx * (cw + 4), y0 + 34))
    p_cu = OUT / "closeup_track1_bf16_fp16_nf4_lloydlut.png"
    cu.save(p_cu); cu.save(ART / p_cu.name)
    (OUT / "track1_m2_lut4_fp16_results.json").write_text(json.dumps(results, indent=2))
    print("Saved 1:1 close-up ->", p_cu, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bf16", "fp16", "nf4", "lloyd16", "merge"])
    args = ap.parse_args()
    if args.mode == "merge":
        merge_results()
    else:
        run_mode(args.mode)


if __name__ == "__main__":
    main()
