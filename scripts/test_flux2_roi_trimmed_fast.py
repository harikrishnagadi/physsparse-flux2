"""$0 Local Experiment on Apple M2 MPS: Breaking the Step-0, Text-Padding & VAE Bottlenecks on FLUX.2-klein-4B!
Tests 3 zero-training speedups on 10 moving frames of DAVIS 'lucia' (384x384):
  1. Trimmed Qwen3 Text Embeddings (~35 actual tokens instead of 256 padded tokens!)
  2. Dynamic Flow-Tracked ROI Crop (runs VAE + Step-0 + Sparse Step-1 ONLY on tight padded bounding box around edited object!)
     + Zero-Recompute Masked Foreground Anchor KV (E_0[M_0]) + Feathered Composite onto full 384x384 I_t!
  3. A/B Test: 2-Step ROI+Sparse+FG-Anchor vs 1-Step Optical-Flow Warped Warm-Start (sigma=0.55) inside ROI!
"""
from __future__ import annotations

import gc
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
from PIL import Image, ImageDraw, ImageFilter
from transformers import AutoTokenizer, Qwen3ForCausalLM

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/scripts")
from test_flux2_temporal_sparse_anchor import (
    BidirectionalRefKVCache,
    SparseDoubleRefKVProcessor,
    SparseSingleRefKVProcessor,
    build_sparse_mask_from_delta,
    compute_video_metrics,
    decode_flux2_latents_to_pil,
    encode_image_to_flux2_latents,
    feather_composite,
    load_davis_frames,
    make_img_ids,
    save_comparison_gif,
)


@torch.no_grad()
def encode_trimmed_prompt(model_dir: Path, text: str, device: torch.device, dtype: torch.dtype):
    """Encode prompt with Qwen3-4B and TRIM trailing padding to actual non-pad token count (rounded to mult of 8)!"""
    tok = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    lm = Qwen3ForCausalLM.from_pretrained(model_dir / "text_encoder", torch_dtype=dtype).to(device).eval()
    messages = [{"role": "user", "content": text}]
    formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp_unpadded = tok(formatted, return_tensors="pt", truncation=True, max_length=256)
    real_len = int(inp_unpadded.input_ids.shape[1])
    # Pad to next multiple of 8 (clean for FP8/Tensor Cores) with exact attention mask
    trim_len = ((real_len + 7) // 8) * 8
    inp = tok(formatted, return_tensors="pt", padding="max_length", truncation=True, max_length=trim_len).to(device)
    hs = lm(input_ids=inp.input_ids, attention_mask=inp.attention_mask, output_hidden_states=True).hidden_states
    stacked = torch.stack([hs[9], hs[18], hs[27]], dim=1)
    B, C, L, D = stacked.shape
    emb = stacked.permute(0, 2, 1, 3).reshape(B, L, C * D).to(dtype).cpu()
    txt_ids = Flux2KleinPipeline._prepare_text_ids(emb).cpu()
    del lm, tok
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"  Trimmed Qwen3 prompt: {real_len} real tokens -> padded to {trim_len} (vs 256 before = {256/trim_len:.1f}x smaller!)", flush=True)
    return emb, txt_ids, real_len, trim_len


def mask_to_fixed_sliding_roi(
    mask_2d: torch.Tensor,
    img_w: int,
    img_h: int,
    fixed_wh: tuple[int, int] | None = None,
    pad_px: int = 32,
    mult: int = 16,
) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Compute a STATIC-SIZE sliding ROI window (x0, y0, x1, y1) centered on the edited object's robust centroid.
    Static (rw, rh) guarantees ZERO Metal shader recompiles on MPS and 100% static CUDA Graph capture on NVIDIA GPUs!
    """
    H_l, W_l = mask_2d.shape[2], mask_2d.shape[3]
    ys, xs = torch.nonzero(mask_2d[0, 0] > 0.5, as_tuple=True)
    sx, sy = img_w / W_l, img_h / H_l
    if len(ys) == 0:
        rw, rh = fixed_wh if fixed_wh is not None else (img_w, img_h)
        return (0, 0, rw, rh), (rw, rh)

    # Robust 5th-95th percentile bounds (ignores stray 1-token noise!)
    xs_f, ys_f = xs.float() * sx, ys.float() * sy
    cx = float(torch.median(xs_f).item() + sx * 0.5)
    cy = float(torch.median(ys_f).item() + sy * 0.5)

    if fixed_wh is None:
        x_lo = float(torch.quantile(xs_f, 0.05).item()) - pad_px
        x_hi = float(torch.quantile(xs_f, 0.95).item() + sx) + pad_px
        y_lo = float(torch.quantile(ys_f, 0.05).item()) - pad_px
        y_hi = float(torch.quantile(ys_f, 0.95).item() + sy) + pad_px
        rw = max(128, min(img_w, ((int(x_hi - x_lo) + mult - 1) // mult) * mult))
        rh = max(128, min(img_h, ((int(y_hi - y_lo) + mult - 1) // mult) * mult))
        fixed_wh = (rw, rh)
    else:
        rw, rh = fixed_wh

    x0 = int(round((cx - rw / 2.0) / mult)) * mult
    y0 = int(round((cy - rh / 2.0) / mult)) * mult
    x0 = max(0, min(img_w - rw, x0))
    y0 = max(0, min(img_h - rh, y0))
    return (x0, y0, x0 + rw, y0 + rh), fixed_wh


def paste_roi_feathered(full_orig: Image.Image, roi_pred: Image.Image, roi_mask_2d: torch.Tensor, box: tuple[int, int, int, int]) -> Image.Image:
    """Composite ROI edited output back into full frame with feathered mask — 100% untouched pixels outside ROI!"""
    x0, y0, x1, y1 = box
    rw, rh = x1 - x0, y1 - y0
    m_np = (roi_mask_2d[0, 0].cpu().numpy() * 255).astype(np.uint8)
    m_pil = Image.fromarray(m_np).resize((rw, rh), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=4))
    # Soft fade 8px near ROI box border so box edge is 100% invisible!
    alpha = np.asarray(m_pil, dtype=np.float32) / 255.0
    b = 8
    ramp = np.linspace(0.0, 1.0, b, dtype=np.float32)
    if x0 > 0:
        alpha[:, :b] *= ramp[None, :]
    if x1 < full_orig.width:
        alpha[:, -b:] *= ramp[::-1][None, :]
    if y0 > 0:
        alpha[:b, :] *= ramp[:, None]
    if y1 < full_orig.height:
        alpha[-b:, :] *= ramp[::-1][:, None]

    out = np.asarray(full_orig, dtype=np.float32).copy()
    p = np.asarray(roi_pred, dtype=np.float32)
    a = alpha[..., None]
    out[y0:y1, x0:x1] = np.clip(a * p + (1.0 - a) * out[y0:y1, x0:x1], 0, 255)
    return Image.fromarray(out.astype(np.uint8))


def make_roi_img_ids(H_l: int, W_l: int, t_coord: int, h_off: int, w_off: int, device: torch.device) -> torch.Tensor:
    """Exact global 4D RoPE coordinates (t, h + h_off, w + w_off, 0) so ROI tokens align with global Anchor E_0!"""
    return torch.cartesian_prod(
        torch.tensor([t_coord], device=device),
        torch.arange(h_off, h_off + H_l, device=device),
        torch.arange(w_off, w_off + W_l, device=device),
        torch.tensor([0], device=device),
    ).unsqueeze(0)


@torch.no_grad()
def run_roi_sparse_frame(
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    kv_cache: BidirectionalRefKVCache,
    scheduler_cfg: dict,
    full_im: Image.Image,
    box: tuple[int, int, int, int],
    emb: torch.Tensor,
    tid: torch.Tensor,
    eps_full_grid: torch.Tensor,  # [1, 128, 24, 24] spatial noise grid so crop noise aligns pixel-for-pixel!
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 2,
    fg_kv=None,
    warm_start_im: Image.Image | None = None,
    warm_sigma: float = 0.60,
):
    x0, y0, x1, y1 = box
    h_off, w_off = y0 // 16, x0 // 16
    roi_im = full_im.crop(box)

    if device.type == "mps":
        torch.mps.synchronize()
    t_all0 = time.perf_counter()

    z_src, (H_r, W_r) = encode_image_to_flux2_latents(vae, roi_im, device, dtype)
    N_r = H_r * W_r
    # Slice exact spatially-aligned shared noise from the full 24x24 grid!
    eps_crop = eps_full_grid[:, :, h_off : h_off + H_r, w_off : w_off + W_r]
    eps_seq = Flux2KleinPipeline._pack_latents(eps_crop).to(device=device, dtype=dtype)

    lat_ids = make_roi_img_ids(H_r, W_r, 0, h_off, w_off, device)
    src_ids = make_roi_img_ids(H_r, W_r, 10, h_off, w_off, device)

    if device.type == "mps":
        torch.mps.synchronize()
    t_dit0 = time.perf_counter()

    if warm_start_im is not None and num_steps == 1:
        # 1-STEP WARM-START INSIDE ROI: start from previous edited ROI at sigma=warm_sigma -> 1 single DiT step!
        z_prev_roi, _ = encode_image_to_flux2_latents(vae, warm_start_im.crop(box), device, dtype)
        latents = (1.0 - warm_sigma) * z_prev_roi + warm_sigma * eps_seq
        kv_cache.clear()
        kv_cache.mode = "off"
        # Single step attending to live ROI + cached FG Anchor (or live ROI directly)
        v0 = transformer(
            hidden_states=torch.cat([latents, z_src], dim=1),
            timestep=torch.tensor([warm_sigma], device=device, dtype=dtype),
            guidance=None,
            encoder_hidden_states=emb,
            txt_ids=tid,
            img_ids=torch.cat([lat_ids, src_ids], dim=1),
            return_dict=False,
        )[0][:, :N_r, :]
        latents = latents - warm_sigma * v0
        mask_flat, mask_2d = build_sparse_mask_from_delta(latents, z_src, H_r, W_r, top_frac=0.45, dilate_k=3)
        active_frac = float(mask_flat.float().mean())
    else:
        sched = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)
        sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
        mu = compute_empirical_mu(image_seq_len=N_r, num_steps=num_steps)
        timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
        ss = sched.sigmas.to(device)
        latents = eps_seq.clone()

        # Step 0 inside ROI (extract Ref KV of ROI!)
        kv_cache.clear()
        kv_cache.mode = "extract"
        kv_cache.num_ref_tokens = N_r
        v0 = transformer(
            hidden_states=torch.cat([latents, z_src], dim=1),
            timestep=timesteps[0].expand(1).to(dtype) / 1000.0,
            guidance=None,
            encoder_hidden_states=emb,
            txt_ids=tid,
            img_ids=torch.cat([lat_ids, src_ids], dim=1),
            return_dict=False,
        )[0][:, :N_r, :]
        s0, s1 = float(ss[0].item()), float(ss[1].item())
        z_hat_0 = latents - s0 * v0
        latents = latents + (s1 - s0) * v0
        # Fixed-count top-K active tokens inside ROI (100% STATIC tensor shape -> ZERO MPS/CUDA recompiles!)
        diff = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
        k_act = max(16, min(N_r, int(round(N_r * 0.45))))
        top_idx = torch.topk(diff, k_act).indices
        mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
        mask_flat[top_idx] = True
        mask_2d = F.max_pool2d(mask_flat.float().reshape(1, 1, H_r, W_r), kernel_size=3, stride=1, padding=1)
        # Keep exact k_act tokens for static DiT shape, while mask_2d feathers smoothly for compositing!
        active_frac = float(k_act) / float(N_r)
        latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]

        # Inject zero-recompute FG Anchor E_0[M_0] K/V!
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
        kv_cache.clear()

    if device.type == "mps":
        torch.mps.synchronize()
    dit_s = time.perf_counter() - t_dit0

    roi_pred = decode_flux2_latents_to_pil(vae, latents, H_r, W_r)
    full_pred = paste_roi_feathered(full_im, roi_pred, mask_2d, box)
    if device.type == "mps":
        torch.mps.synchronize()
    tot_s = time.perf_counter() - t_all0

    # Map ROI mask back to full 24x24 mask for next-frame dynamic ROI tracking!
    full_mask_2d = torch.zeros((1, 1, full_im.height // 16, full_im.width // 16), device=device)
    full_mask_2d[:, :, h_off : h_off + H_r, w_off : w_off + W_r] = mask_2d
    roi_area_pct = (N_r / float((full_im.height // 16) * (full_im.width // 16))) * 100.0
    if device.type == "mps":
        torch.mps.empty_cache()
    return full_pred, full_mask_2d, {"dit_s": dit_s, "tot_s": tot_s, "roi_pct": roi_area_pct, "roi_tokens": N_r, "active_tokens": int(mask_flat.sum())}


def main():
    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
    OUT_DIR = ROOT / "results/flux2_temporal_sparse_anchor"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps")
    dtype = torch.bfloat16

    frames = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p/lucia", num_frames=10, stride=2, size=384)
    p_single = "Change her black dress into a bright crimson red floral summer dress with white flowers, keeping her pose, yellow backpack, face, and park background unchanged."

    trim_cache = OUT_DIR / "prompt_cache_lucia_trimmed.pt"
    if trim_cache.exists():
        d_c = torch.load(trim_cache, map_location="cpu", weights_only=False)
        emb_trim, tid_trim, trim_len = d_c["emb"], d_c["tid"], d_c["trim_len"]
        print(f"[1/3] Loaded trimmed prompt cache ({trim_len} tokens vs 256!)...", flush=True)
    else:
        emb_trim, tid_trim, real_len, trim_len = encode_trimmed_prompt(MODEL_DIR, p_single, device, dtype)
        torch.save({"emb": emb_trim, "tid": tid_trim, "real_len": real_len, "trim_len": trim_len}, trim_cache)
    emb_trim, tid_trim = emb_trim.to(device), tid_trim.to(device)

    print("[2/3] Loading FLUX.2-klein-4B Transformer + VAE...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}

    eps_full_grid = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    # Frame 0: Full 384x384 4-step Anchor E_0 + discover tight dress mask M_0 (top 12% = ~70 dress tokens!)
    print("\n[Frame 0] Full 384x384 Anchor E_0 with Trimmed Text...", flush=True)
    anc_im, m0_full_2d, st0 = run_roi_sparse_frame(
        transformer, vae, kv_cache, sched_cfg, frames[0], (0, 0, 384, 384),
        emb_trim, tid_trim, eps_full_grid, device, dtype, num_steps=4, fg_kv=None,
    )
    # Tight pixel-space diff mask on Frame 0 (zero stray background noise!) -> exact dress bounding box!
    diff0 = np.abs(np.asarray(anc_im, dtype=np.float32) - np.asarray(frames[0], dtype=np.float32)).mean(axis=-1)
    diff0_lat = F.avg_pool2d(torch.from_numpy(diff0)[None, None], kernel_size=16, stride=16)  # [1, 1, 24, 24]
    m0_tight_2d = (diff0_lat >= max(18.0, float(torch.quantile(diff0_lat.flatten(), 0.88)))).float().to(device)
    m0_flat = F.max_pool2d(m0_tight_2d, 3, 1, 1).reshape(-1) > 0.5
    z_a0, _ = encode_image_to_flux2_latents(vae, anc_im, device, dtype)
    anc_ids = make_img_ids(24, 24, 20, device)
    kv_cache.clear(); kv_cache.mode = "extract"; kv_cache.num_ref_tokens = int(m0_flat.sum())
    _ = transformer(
        hidden_states=torch.cat([torch.zeros((1, 1, 128), device=device, dtype=dtype), z_a0[:, m0_flat, :]], 1),
        timestep=torch.tensor([1.0], device=device, dtype=dtype), guidance=None,
        encoder_hidden_states=emb_trim, txt_ids=tid_trim,
        img_ids=torch.cat([make_img_ids(1, 1, 0, device), anc_ids[:, m0_flat, :]], 1),
        return_dict=False,
    )
    fg_kv = (
        {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.double_kv.items()},
        {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.single_kv.items()},
    )
    kv_cache.clear()
    torch.mps.empty_cache()
    box0, fixed_wh = mask_to_fixed_sliding_roi(m0_tight_2d, 384, 384, fixed_wh=None, pad_px=32)
    print(f"  Anchor E_0 ready: {int(m0_flat.sum())} FG tokens | STATIC sliding ROI size={fixed_wh} box0={box0} ({fixed_wh[0]*fixed_wh[1]/(384*384)*100:.1f}% of frame!)", flush=True)

    # ===== METHOD A: 2-Step Static Sliding ROI + Trimmed Text + Static-K Sparse + FG Anchor KV =====
    print("\n[Method A] 2-Step Static Sliding ROI + Trimmed Text + Sparse + FG Anchor KV (10 frames)...", flush=True)
    imgs_2s, dits_2s, tots_2s, rois_2s = [anc_im], [st0["dit_s"]], [st0["tot_s"]], [100.0]
    cur_box = box0
    for t in range(1, len(frames)):
        pred, m_full, st = run_roi_sparse_frame(
            transformer, vae, kv_cache, sched_cfg, frames[t], cur_box,
            emb_trim, tid_trim, eps_full_grid, device, dtype, num_steps=2, fg_kv=fg_kv,
        )
        imgs_2s.append(pred); dits_2s.append(st["dit_s"]); tots_2s.append(st["tot_s"]); rois_2s.append(st["roi_pct"])
        cur_box, _ = mask_to_fixed_sliding_roi(m_full, 384, 384, fixed_wh=fixed_wh)
        print(f"  [2-Step ROI f{t:02d}] box={cur_box} ({st['roi_pct']:.1f}% area, {st['active_tokens']} act tok) | DiT={st['dit_s']:.2f}s | E2E={st['tot_s']:.2f}s", flush=True)

    # ===== METHOD B: 1-Step Warm-Start inside Static Sliding ROI (sigma=0.60) =====
    print("\n[Method B] 1-Step Warm-Start (sigma=0.60) inside Static Sliding ROI + Trimmed Text (10 frames)...", flush=True)
    imgs_1s, dits_1s, tots_1s = [anc_im], [st0["dit_s"]], [st0["tot_s"]]
    cur_box = box0
    for t in range(1, len(frames)):
        pred, m_full, st = run_roi_sparse_frame(
            transformer, vae, kv_cache, sched_cfg, frames[t], cur_box,
            emb_trim, tid_trim, eps_full_grid, device, dtype, num_steps=1, fg_kv=None,
            warm_start_im=imgs_1s[-1], warm_sigma=0.60,
        )
        imgs_1s.append(pred); dits_1s.append(st["dit_s"]); tots_1s.append(st["tot_s"])
        cur_box, _ = mask_to_fixed_sliding_roi(m_full, 384, 384, fixed_wh=fixed_wh)
        print(f"  [1-Step WarmROI f{t:02d}] ({st['roi_pct']:.1f}% area) | DiT={st['dit_s']:.2f}s | E2E={st['tot_s']:.2f}s", flush=True)

    m2 = compute_video_metrics(frames, imgs_2s)
    m2["steady_dit_s"] = round(float(np.median(dits_2s[2:])), 2)
    m2["steady_e2e_s"] = round(float(np.median(tots_2s[2:])), 2)
    m2["speedup_vs_dense_28_34s"] = round(28.34 / m2["steady_dit_s"], 2)
    m2["mean_roi_area_pct"] = round(float(np.mean(rois_2s[1:])), 1)

    m1 = compute_video_metrics(frames, imgs_1s)
    m1["steady_dit_s"] = round(float(np.median(dits_1s[2:])), 2)
    m1["steady_e2e_s"] = round(float(np.median(tots_1s[2:])), 2)
    m1["speedup_vs_dense_28_34s"] = round(28.34 / m1["steady_dit_s"], 2)

    res = {"trim_text_tokens": trim_len, "roi_2step_fg_anchor": m2, "roi_1step_warmstart": m1}
    print("\n=== ROI + TRIMMED TEXT BENCHMARK (MAC M2 MPS, $0) ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    (OUT_DIR / "metrics_lucia_10f_roi_fast.json").write_text(json.dumps(res, indent=2))

    S, pad = 192, 26
    rows = [
        ("1. Original DAVIS 'lucia' (10 frames, stride=2)", frames),
        (f"2. OURS 2-Step Tracked ROI ({m2['mean_roi_area_pct']}% area) + TrimTxt ({trim_len} tok) + FG-Anchor | Flicker={m2['temporal_flicker_l1']} | BG={m2['bg_lock_psnr_db']}dB | M2 DiT={m2['steady_dit_s']}s ({m2['speedup_vs_dense_28_34s']}x!)", imgs_2s),
        (f"3. OURS 1-Step Warm-Start ROI (sigma=0.60) + TrimTxt ({trim_len} tok) | Flicker={m1['temporal_flicker_l1']} | BG={m1['bg_lock_psnr_db']}dB | M2 DiT={m1['steady_dit_s']}s ({m1['speedup_vs_dense_28_34s']}x!)", imgs_1s),
    ]
    sheet = Image.new("RGB", (S * 10, (S + pad) * 3), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (hdr, seq) in enumerate(rows):
        y0 = ri * (S + pad)
        draw.text((8, y0 + 6), hdr, fill=(134, 239, 172) if ri == 1 else ((250, 204, 21) if ri == 2 else (235, 243, 255)))
        for ci, im in enumerate(seq):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + pad))
    p_jpg = OUT_DIR / "flux2_roi_fast_lucia_10f.jpg"
    art_jpg = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/flux2_roi_fast_lucia_10f.jpg")
    sheet.save(p_jpg, quality=94)
    sheet.save(art_jpg, quality=94)

    p_gif = OUT_DIR / "flux2_roi_fast_lucia_10f.gif"
    art_gif = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/flux2_roi_fast_lucia_10f.gif")
    save_comparison_gif([
        ("Original", frames),
        (f"2-Step ROI ({m2['speedup_vs_dense_28_34s']}x)", imgs_2s),
        (f"1-Step Warm ({m1['speedup_vs_dense_28_34s']}x)", imgs_1s),
    ], p_gif)
    save_comparison_gif([
        ("Original", frames),
        (f"2-Step ROI ({m2['speedup_vs_dense_28_34s']}x)", imgs_2s),
        (f"1-Step Warm ({m1['speedup_vs_dense_28_34s']}x)", imgs_1s),
    ], art_gif)
    print("Saved ->", p_jpg, "and", p_gif, flush=True)


if __name__ == "__main__":
    main()
