"""$0 Local 45-Second Clean Verification:
1. Tight Sparse Step 0 (k_act=60 strictly matching 0B-VRAM LUT-3 Router -> fixes shin/grass shift!)
2. Safe Step-1-ONLY block skip (0 blocks skipped in Step 0! Skip 4 or 6 lowest-norm 2.1% Step-1 blocks,
   testing both direct skip and temporal residual reuse from Frame t-1!).
Saves 1:1 native close-up PNG for strict pixel-by-pixel visual verification BEFORE Spot L4 benchmark!
"""
from __future__ import annotations

import json
import sys
import time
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
from lut3_model import compute_fg_bg_prototypes, extract_patch_features_48bit
from test_sparse_s0_and_block_skip import (
    BlockSkipController,
    load_trained_lut3_router,
    psnr_pil,
    run_lut3_discrete_numpy,
    run_roi_frame_experiment,
)


def main():
    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
    OUT = ROOT / "lop3_router/runs/router_v1"
    ART = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")
    device = torch.device("mps")
    dtype = torch.bfloat16

    circuit, tau = load_trained_lut3_router(OUT / "router_circuit.json", device)
    frames = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p/lucia", num_frames=10, stride=2, size=384)
    pc = torch.load(ROOT / "results/flux2_roi_v2_multiclip/prompt_trim_lucia.pt", map_location="cpu", weights_only=False)
    emb, tid = pc["emb"].to(device, dtype), pc["tid"].to(device)

    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))
    blk_ctrl = BlockSkipController()
    blk_ctrl.install(transformer)
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
    eps_full = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    anc0, _, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[0], (0, 0, 384, 384), emb, tid, eps_full, device, dtype, num_steps=4, k_act=128)
    fg_kv, m0_tight, _, _ = extract_fg_anchor_kv(transformer, vae, kv_cache, anc0, frames[0], emb, tid, device, dtype)
    m0_np = m0_tight[0, 0].cpu().numpy()

    rgbs_24 = [np.asarray(f.resize((24, 24), Image.BILINEAR), dtype=np.float32) / 255.0 for f in frames]
    fg_p, bg_p = compute_fg_bg_prototypes(rgbs_24[0], m0_np)
    router_masks = [m0_np]
    m_cur = m0_np.copy()
    for t in range(1, len(frames)):
        f48 = extract_patch_features_48bit(rgbs_24[t], rgbs_24[t - 1], m_cur, fg_p, bg_p)
        m_cur = (run_lut3_discrete_numpy(circuit, f48) >= tau).astype(np.float32).reshape(24, 24)
        if m_cur.sum() >= 6:
            fg_p = 0.85 * fg_p + 0.15 * rgbs_24[t][m_cur > 0.5].mean(axis=0)
        router_masks.append(m_cur)

    box = (64, 96, 224, 368)
    # Test 4 clean configurations (NEVER skip Step 0 blocks! Only tighten k_act=60 + skip lowest-norm 2.1% Step-1 blocks!)
    configs = [
        ("1_v2_base_k86", False, 86, set()),
        ("2_sparseS0_k60", True, 60, set()),
        ("3_spS0_k60_skipS1_4", True, 60, {1, 2, 3, 8}),
        ("4_spS0_k60_skipS1_6", True, 60, {1, 2, 3, 8, 9, 10}),
    ]
    seqs, metrics = {}, {}
    for cname, use_sp0, ka, ss1 in configs:
        outs = [anc0]
        dits, tots = [], []
        for idx in range(1, len(frames)):
            im_t, ds, ts = run_roi_frame_experiment(
                transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[idx], box, emb, tid, eps_full, device, dtype,
                num_steps=2, k_act=ka, fg_kv=fg_kv,
                pre_step0_mask_24x24=router_masks[idx] if use_sp0 else None,
                skip_s0_blocks=set(), skip_s1_blocks=ss1,
            )
            outs.append(im_t); dits.append(ds); tots.append(ts)
        m = compute_video_metrics(frames, outs)
        m["m2_dit_s"] = round(float(np.median(dits)), 2)
        m["m2_e2e_s"] = round(float(np.median(tots)), 2)
        m["speedup_vs_dense"] = round(28.34 / m["m2_dit_s"], 2)
        m["psnr_vs_v2_db"] = 60.0 if cname == "1_v2_base_k86" else round(float(np.mean([psnr_pil(seqs["1_v2_base_k86"][i], outs[i]) for i in range(1, len(frames))])), 2)
        seqs[cname] = outs; metrics[cname] = m
        print(f"  [{cname:22s}] M2 DiT={m['m2_dit_s']:.2f}s ({m['speedup_vs_dense']:.1f}x vs Dense) | PSNR vs v2={m['psnr_vs_v2_db']}dB | BG={m['bg_lock_psnr_db']}dB | Flicker={m['temporal_flicker_l1']}", flush=True)

    # Save 1:1 close-up comparison on f05 & f08!
    cw, ch = 160, 272
    cu = Image.new("RGB", (cw * 4 + 12, (ch + 26) * 2), (12, 16, 26))
    dc = ImageDraw.Draw(cu)
    for r_i, fi in enumerate([5, 8]):
        y0 = r_i * (ch + 26)
        for idx, (cname, _, _, _) in enumerate(configs):
            m = metrics[cname]
            dc.text((idx * (cw + 4) + 4, y0 + 5), f"{cname[:15]} {m['m2_dit_s']}s f{fi}", fill=(120, 245, 185) if idx > 0 else (230, 238, 250))
            cu.paste(seqs[cname][fi].crop(box), (idx * (cw + 4), y0 + 26))
    p_cu = OUT / "closeup_clean_spS0_s1skip.png"
    cu.save(p_cu); cu.save(ART / p_cu.name)
    (OUT / "clean_spS0_s1skip_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved ->", p_cu, flush=True)


if __name__ == "__main__":
    main()
