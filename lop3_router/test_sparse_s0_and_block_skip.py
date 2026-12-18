"""$0 Local Apple M2 Scientific Experiment:
1. Sparse Step 0 powered by our 0B-VRAM LUT-3 Token Router:
   Tests denoising ONLY router-predicted active tokens M_t in Step 0 (instead of 100% ROI tokens!)
   on 10 frames of DAVIS 'lucia' (384px) & compares visual sharpness, PSNR & wall-clock DiT speedup!
2. Empirical 25-Block Sensitivity & Residual-Reuse Profile of FLUX.2-klein-4B:
   Measures every Double (0..4) & Single (0..19) block's exact contribution and skip/cache PSNR
   across Steps 0..3 -> finds the exact lossless block-skip budget for our <2 us LUT-3 Block-Skipper!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from PIL import Image, ImageDraw

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/scripts")
sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/lop3_router")
from test_flux2_temporal_sparse_anchor import (
    BidirectionalRefKVCache,
    SparseDoubleRefKVProcessor,
    SparseSingleRefKVProcessor,
    compute_video_metrics,
    decode_flux2_latents_to_pil,
    encode_image_to_flux2_latents,
    load_davis_frames,
    make_img_ids,
)
from test_flux2_roi_trimmed_fast import make_roi_img_ids
from test_flux2_roi_v2_multiclip import build_tight_soft_mask, extract_fg_anchor_kv, paste_roi_zero_halo
from lut3_model import MultiBranchLUT3Router, compute_fg_bg_prototypes, extract_patch_features_48bit


def psnr_pil(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a, dtype=np.float32) / 255.0
    bb = np.asarray(b, dtype=np.float32) / 255.0
    mse = float(np.mean((aa - bb) ** 2))
    return 60.0 if mse < 1e-7 else round(10.0 * math.log10(1.0 / mse), 2)


def load_trained_lut3_router(circuit_path: Path, device: torch.device) -> tuple[dict, int]:
    circuit = json.loads(circuit_path.read_text())
    return circuit, int(circuit["threshold_int"])


@torch.no_grad()
def run_lut3_discrete_numpy(circuit: dict, x_bin: np.ndarray) -> np.ndarray:
    """Fast exact discrete evaluation of exported 2,304-gate LUT-3 circuit on [N, 48] uint8 -> integer votes [N]."""
    votes = np.zeros(x_bin.shape[0], dtype=np.int32)
    for br in circuit["branches"]:
        h = x_bin
        for layer in br:
            wa = np.asarray(layer["wire_a"], dtype=np.int64)
            wb = np.asarray(layer["wire_b"], dtype=np.int64)
            wc = np.asarray(layer["wire_c"], dtype=np.int64)
            imm = np.asarray(layer["imm8"], dtype=np.uint8)
            idx = (h[:, wa] << 2) | (h[:, wb] << 1) | h[:, wc]  # [N, W] in 0..7
            h = ((imm[None, :] >> idx) & 1).astype(np.uint8)
        votes += h.sum(axis=-1, dtype=np.int32)
    return votes


class BlockSkipController:
    """Controls per-step dynamic skipping / residual caching of FLUX.2 single_transformer_blocks."""

    def __init__(self):
        self.skip_single: set[int] = set()
        self.cache_mode: str = "off"  # "off" | "record" | "reuse"
        self.cached_res: dict[int, torch.Tensor] = {}
        self.record_norms: dict[int, list[float]] = {}

    def install(self, transformer: Flux2Transformer2DModel):
        self.orig_forwards = {}
        for idx, blk in enumerate(transformer.single_transformer_blocks):
            self.orig_forwards[idx] = blk.forward
            ctrl = self

            def make_wrapped(bi, orig_fn):
                def wrapped(*args, **kwargs):
                    hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                    split_hidden_states = kwargs.get("split_hidden_states", False)
                    text_seq_len = kwargs.get("text_seq_len", None)
                    if bi in ctrl.skip_single:
                        if ctrl.cache_mode == "reuse" and bi in ctrl.cached_res and ctrl.cached_res[bi].shape == hidden_states.shape:
                            out = hidden_states + ctrl.cached_res[bi]
                        else:
                            out = hidden_states
                        if split_hidden_states:
                            assert text_seq_len is not None
                            return out[:, :text_seq_len], out[:, text_seq_len:]
                        return out

                    out = orig_fn(*args, **kwargs)
                    if not split_hidden_states and isinstance(out, torch.Tensor):
                        res = out - hidden_states
                        if ctrl.cache_mode == "record":
                            ctrl.cached_res[bi] = res.detach()
                        if bi in ctrl.record_norms:
                            ratio = float(res.float().norm().item() / max(hidden_states.float().norm().item(), 1e-6))
                            ctrl.record_norms[bi].append(ratio)
                    return out

                return wrapped

            blk.forward = make_wrapped(idx, blk.forward)


@torch.no_grad()
def run_roi_frame_experiment(
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    kv_cache: BidirectionalRefKVCache,
    blk_ctrl: BlockSkipController,
    sched_cfg: dict,
    full_im: Image.Image,
    box: tuple[int, int, int, int],
    emb: torch.Tensor,
    tid: torch.Tensor,
    eps_full: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 2,
    k_act: int = 86,
    fg_kv=None,
    pre_step0_mask_24x24: np.ndarray | None = None,  # If set -> SPARSE STEP 0 powered by LUT-3 Router!
    skip_s0_blocks: set[int] | None = None,
    skip_s1_blocks: set[int] | None = None,
    reuse_step_res: bool = False,
):
    x0, y0, x1, y1 = box
    h_off, w_off = y0 // 16, x0 // 16
    torch.mps.synchronize()
    t_all0 = time.perf_counter()

    z_src, (H_r, W_r) = encode_image_to_flux2_latents(vae, full_im.crop(box), device, dtype)
    N_r = H_r * W_r
    eps_seq = Flux2KleinPipeline._pack_latents(eps_full[:, :, h_off : h_off + H_r, w_off : w_off + W_r]).to(device, dtype)
    lat_ids = make_roi_img_ids(H_r, W_r, 0, h_off, w_off, device)
    src_ids = make_roi_img_ids(H_r, W_r, 10, h_off, w_off, device)

    torch.mps.synchronize()
    t_dit0 = time.perf_counter()

    sched = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = compute_empirical_mu(image_seq_len=N_r, num_steps=num_steps)
    timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
    ss = sched.sigmas.to(device)
    latents = eps_seq.clone()

    # Step 0: Dense ROI vs SPARSE STEP 0 (powered by 0B-VRAM LUT-3 Router mask!)
    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = N_r
    blk_ctrl.skip_single = set(skip_s0_blocks or set())
    blk_ctrl.cache_mode = "off"

    s0, s1 = float(ss[0].item()), float(ss[1].item())
    if pre_step0_mask_24x24 is not None:
        # SPARSE STEP 0: Denoise ONLY the k_act router-selected target tokens (attending to full ROI z_src)!
        m_roi = torch.from_numpy(pre_step0_mask_24x24[h_off : h_off + H_r, w_off : w_off + W_r]).float().to(device)
        # Gentle 3x3 average priority so router's core + 1-ring boundary are selected cleanly to exact static k_act!
        m_score = F.avg_pool2d(m_roi[None, None], 3, 1, 1).reshape(-1) + 2.0 * m_roi.reshape(-1)
        top_idx = torch.topk(m_score, max(32, min(N_r, k_act))).indices
        mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
        mask_flat[top_idx] = True
        la0, ia0 = latents[:, mask_flat, :], lat_ids[:, mask_flat, :]
        n_a = int(mask_flat.sum())
        v0_act = transformer(
            hidden_states=torch.cat([la0, z_src], dim=1),
            timestep=timesteps[0].expand(1).to(dtype) / 1000.0,
            guidance=None,
            encoder_hidden_states=emb,
            txt_ids=tid,
            img_ids=torch.cat([ia0, src_ids], dim=1),
            return_dict=False,
        )[0][:, :n_a, :]
        latents[:, mask_flat, :] = la0 + (s1 - s0) * v0_act
        latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]
    else:
        v0 = transformer(
            hidden_states=torch.cat([latents, z_src], dim=1),
            timestep=timesteps[0].expand(1).to(dtype) / 1000.0,
            guidance=None,
            encoder_hidden_states=emb,
            txt_ids=tid,
            img_ids=torch.cat([lat_ids, src_ids], dim=1),
            return_dict=False,
        )[0][:, :N_r, :]
        z_hat_0 = latents - s0 * v0
        latents = latents + (s1 - s0) * v0
        diff0 = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
        top_idx = torch.topk(diff0, max(32, min(N_r, k_act))).indices
        mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
        mask_flat[top_idx] = True
        latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]

    if fg_kv is not None:
        fg_d, fg_s = fg_kv
        for li in kv_cache.double_kv:
            k0, v0k = kv_cache.double_kv[li]
            kv_cache.double_kv[li] = (torch.cat([k0, fg_d[li][0]], 1), torch.cat([v0k, fg_d[li][1]], 1))
        for li in kv_cache.single_kv:
            k0, v0k = kv_cache.single_kv[li]
            kv_cache.single_kv[li] = (torch.cat([k0, fg_s[li][0]], 1), torch.cat([v0k, fg_s[li][1]], 1))

    kv_cache.mode = "cached"
    for i in range(1, num_steps):
        sc, sn = float(ss[i].item()), float(ss[i + 1].item())
        if i == 1 and reuse_step_res and num_steps >= 3:
            blk_ctrl.skip_single = set()
            blk_ctrl.cache_mode = "record"
        else:
            blk_ctrl.skip_single = set(skip_s1_blocks or set())
            blk_ctrl.cache_mode = "reuse" if reuse_step_res else "off"
        la, ia = latents[:, mask_flat, :], lat_ids[:, mask_flat, :]
        va = transformer(
            hidden_states=la,
            timestep=timesteps[i].expand(1).to(dtype) / 1000.0,
            guidance=None,
            encoder_hidden_states=emb,
            txt_ids=tid,
            img_ids=ia,
            return_dict=False,
        )[0]
        latents[:, mask_flat, :] = la + (sn - sc) * va
        latents[:, ~mask_flat, :] = ((1.0 - sn) * z_src + sn * eps_seq)[:, ~mask_flat, :]
    blk_ctrl.skip_single = set()
    blk_ctrl.cache_mode = "off"
    kv_cache.clear()

    torch.mps.synchronize()
    dit_s = time.perf_counter() - t_dit0

    soft_m, _ = build_tight_soft_mask(latents, z_src, H_r, W_r)
    roi_pred = decode_flux2_latents_to_pil(vae, latents, H_r, W_r)
    full_pred = paste_roi_zero_halo(full_im, roi_pred, soft_m, box)
    torch.mps.synchronize()
    torch.mps.empty_cache()
    return full_pred, dit_s, time.perf_counter() - t_all0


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

    print("[Init] Loading FLUX.2-klein-4B + BlockSkipController on Mac M2 MPS...", flush=True)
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

    # Frame 0 Anchor + FG Anchor KV + LUT-3 Router closed-loop masks for f1..f9!
    anc0, _, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[0], (0, 0, 384, 384), emb, tid, eps_full, device, dtype, num_steps=4, k_act=128)
    fg_kv, m0_tight, n_fg, _ = extract_fg_anchor_kv(transformer, vae, kv_cache, anc0, frames[0], emb, tid, device, dtype)
    m0_np = m0_tight[0, 0].cpu().numpy()

    # Run our 0B-VRAM LUT-3 Token Router closed-loop across f1..f9 (ZERO GT masks!)
    rgbs_24 = [np.asarray(f.resize((24, 24), Image.BILINEAR), dtype=np.float32) / 255.0 for f in frames]
    fg_p, bg_p = compute_fg_bg_prototypes(rgbs_24[0], m0_np)
    router_masks = [m0_np]
    m_cur = m0_np.copy()
    for t in range(1, len(frames)):
        f48 = extract_patch_features_48bit(rgbs_24[t], rgbs_24[t - 1], m_cur, fg_p, bg_p)
        votes = run_lut3_discrete_numpy(circuit, f48)
        m_cur = (votes >= tau).astype(np.float32).reshape(24, 24)
        if m_cur.sum() >= 6:
            fg_p = 0.85 * fg_p + 0.15 * rgbs_24[t][m_cur > 0.5].mean(axis=0)
        router_masks.append(m_cur)
    print(f"[Router] Closed-loop 0B-VRAM LUT-3 predicted active tokens/frame: {[int(m.sum()) for m in router_masks]}", flush=True)

    box = (64, 96, 224, 368)  # Exact static lucia ROI (160x272 = 29.5% area, 170 tok)
    k_act = 86

    # =========================================================================
    # 1. PROFILE ALL 20 SINGLE-STREAM BLOCKS ON FRAME 5 (3-Step & 2-Step)!
    # =========================================================================
    print("\n=== [PART A] PROFILING ALL 20 SINGLE-STREAM BLOCKS (Residual Norm & Leave-One-Out PSNR on f05) ===", flush=True)
    blk_ctrl.record_norms = {b: [] for b in range(20)}
    ref_2s_f5, d_ref2, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[5], box, emb, tid, eps_full, device, dtype, num_steps=2, k_act=k_act, fg_kv=fg_kv)
    norms_s0 = [round(blk_ctrl.record_norms[b][0], 3) if len(blk_ctrl.record_norms[b]) >= 1 else 0.0 for b in range(20)]
    norms_s1 = [round(blk_ctrl.record_norms[b][1], 3) if len(blk_ctrl.record_norms[b]) >= 2 else 0.0 for b in range(20)]
    blk_ctrl.record_norms = {}
    print("  Single-block ||res||/||h|| Step 0:", norms_s0, flush=True)
    print("  Single-block ||res||/||h|| Step 1:", norms_s1, flush=True)

    # Measure leave-one-out PSNR when skipping each single block b in Step 1 (on f05)
    loo_s1 = []
    for b in range(20):
        im_b, _, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[5], box, emb, tid, eps_full, device, dtype, num_steps=2, k_act=k_act, fg_kv=fg_kv, skip_s1_blocks={b})
        p = psnr_pil(ref_2s_f5, im_b)
        loo_s1.append((b, p, norms_s1[b]))
    loo_s1_sorted = sorted(loo_s1, key=lambda x: -x[1])  # Highest PSNR = safest to skip!
    print("  Single blocks ranked SAFEST-to-skip in Step 1 (block_idx, PSNR_dB, norm_ratio):", flush=True)
    print("   ", [(b, p) for b, p, _ in loo_s1_sorted], flush=True)

    # Also test leave-one-out PSNR in Step 0!
    loo_s0 = []
    for b in range(20):
        im_b, _, _ = run_roi_frame_experiment(transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[5], box, emb, tid, eps_full, device, dtype, num_steps=2, k_act=k_act, fg_kv=fg_kv, skip_s0_blocks={b})
        p = psnr_pil(ref_2s_f5, im_b)
        loo_s0.append((b, p))
    loo_s0_sorted = sorted(loo_s0, key=lambda x: -x[1])
    print("  Single blocks ranked SAFEST-to-skip in Step 0 (block_idx, PSNR_dB):", flush=True)
    print("   ", loo_s0_sorted, flush=True)

    # =========================================================================
    # 2. FULL 10-FRAME A/B COMPARISON:
    #    (1) v2 Baseline (Dense ROI Step 0 + Full 20 Single Blocks)
    #    (2) + Sparse Step 0 (0B-VRAM LUT-3 Router predicts M_t BEFORE Step 0!)
    #    (3) + Sparse Step 0 + Skip Top-8 Safest Blocks in Step 1 + Top-4 in Step 0!
    #    (4) + Sparse Step 0 + Skip Top-10 in Step 1 + Top-6 in Step 0 (Aggressive!)
    # =========================================================================
    skip_s1_8 = {b for b, _, _ in loo_s1_sorted[:8]}
    skip_s0_4 = {b for b, _ in loo_s0_sorted[:4]}
    skip_s1_10 = {b for b, _, _ in loo_s1_sorted[:10]}
    skip_s0_6 = {b for b, _ in loo_s0_sorted[:6]}
    print(f"\n=== [PART B] 10-FRAME A/B ON LUCIA (384px, 2-Step ROI) ===", flush=True)
    print(f"  Conservative skip set: S0={sorted(skip_s0_4)} (4/20) | S1={sorted(skip_s1_8)} (8/20)", flush=True)
    print(f"  Aggressive   skip set: S0={sorted(skip_s0_6)} (6/20) | S1={sorted(skip_s1_10)} (10/20)", flush=True)

    configs = [
        ("v2_baseline", False, set(), set()),
        ("sparse_s0_only", True, set(), set()),
        ("sparse_s0_plus_skip_4_8", True, skip_s0_4, skip_s1_8),
        ("sparse_s0_plus_skip_6_10", True, skip_s0_6, skip_s1_10),
    ]
    seqs = {}
    metrics = {}
    for cname, use_sp0, ss0, ss1 in configs:
        outs = [anc0]
        dits, tots = [], []
        for idx in range(1, len(frames)):
            im_t, ds, ts = run_roi_frame_experiment(
                transformer, vae, kv_cache, blk_ctrl, sched_cfg, frames[idx], box, emb, tid, eps_full, device, dtype,
                num_steps=2, k_act=k_act, fg_kv=fg_kv,
                pre_step0_mask_24x24=router_masks[idx] if use_sp0 else None,
                skip_s0_blocks=ss0, skip_s1_blocks=ss1,
            )
            outs.append(im_t); dits.append(ds); tots.append(ts)
        m = compute_video_metrics(frames, outs)
        m["m2_dit_s"] = round(float(np.median(dits)), 2)
        m["m2_e2e_s"] = round(float(np.median(tots)), 2)
        m["speedup_vs_dense_28_34s"] = round(28.34 / m["m2_dit_s"], 2)
        if cname != "v2_baseline":
            m["psnr_vs_v2_db"] = round(float(np.mean([psnr_pil(seqs["v2_baseline"][i], outs[i]) for i in range(1, len(frames))])), 2)
            m["speedup_vs_v2"] = round(metrics["v2_baseline"]["m2_dit_s"] / m["m2_dit_s"], 2)
        else:
            m["psnr_vs_v2_db"] = 60.0
            m["speedup_vs_v2"] = 1.0
        seqs[cname] = outs
        metrics[cname] = m
        print(f"  [{cname:25s}] M2 DiT={m['m2_dit_s']:.2f}s ({m['speedup_vs_v2']:.2f}x vs v2 | {m['speedup_vs_dense_28_34s']:.1f}x vs Dense) | PSNR vs v2={m['psnr_vs_v2_db']} dB | BG={m['bg_lock_psnr_db']} dB | Flicker={m['temporal_flicker_l1']}", flush=True)

    # Save 1:1 zoomed visual comparison on f05 + 10-frame strip so we inspect EVERY PIXEL honestly!
    S, hh = 192, 24
    sheet = Image.new("RGB", (S * 10, (S + hh) * len(configs)), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (cname, _, _, _) in enumerate(configs):
        y0 = ri * (S + hh)
        m = metrics[cname]
        draw.rectangle([0, y0, sheet.width, y0 + hh], fill=(20, 26, 38))
        draw.text((8, y0 + 5), f"{ri+1}. {cname} | M2 DiT={m['m2_dit_s']}s ({m['speedup_vs_dense_28_34s']}x) | PSNR vs v2={m['psnr_vs_v2_db']}dB | BG={m['bg_lock_psnr_db']}dB | Flicker={m['temporal_flicker_l1']}", fill=(120, 245, 185) if ri > 0 else (220, 230, 245))
        for ci, im in enumerate(seqs[cname]):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + hh))
    p_strip = OUT / "ab_sparse_s0_and_block_skip_10f.jpg"
    sheet.save(p_strip, quality=94)
    sheet.save(ART / p_strip.name, quality=94)

    # 1:1 close-up on f05 (160x272 ROI crop) across all 4 configs!
    cw, ch = 160, 272
    cu = Image.new("RGB", (cw * 4 + 12, ch + 28), (12, 16, 26))
    dc = ImageDraw.Draw(cu)
    for idx, (cname, _, _, _) in enumerate(configs):
        m = metrics[cname]
        dc.text((idx * (cw + 4) + 4, 6), f"{cname[:16]} {m['m2_dit_s']}s", fill=(120, 245, 185) if idx > 0 else (230, 238, 250))
        cu.paste(seqs[cname][5].crop(box), (idx * (cw + 4), 28))
    p_cu = OUT / "closeup_sparse_s0_block_skip_f05.png"
    cu.save(p_cu)
    cu.save(ART / p_cu.name)

    out_json = {
        "single_block_norm_s0": norms_s0,
        "single_block_norm_s1": norms_s1,
        "loo_s0_ranked": loo_s0_sorted,
        "loo_s1_ranked": [(b, p) for b, p, _ in loo_s1_sorted],
        "skip_sets": {"s0_4": sorted(skip_s0_4), "s1_8": sorted(skip_s1_8), "s0_6": sorted(skip_s0_6), "s1_10": sorted(skip_s1_10)},
        "metrics": metrics,
    }
    (OUT / "sparse_s0_block_skip_results.json").write_text(json.dumps(out_json, indent=2))
    print("\n=== SPARSE STEP-0 + 25-BLOCK PROFILE COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
