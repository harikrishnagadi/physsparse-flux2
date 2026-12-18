"""$0 Local Apple M2 MPS Benchmark (v2):
Zero-Halo Tight-Mask 2-Step Static Sliding ROI + Trimmed Qwen3 Text + Zero-Recompute FG Anchor KV
Tested across 4 diverse 10-frame DAVIS videos (lucia, breakdance, car-roundabout, blackswan) at 384x384.
"""
from __future__ import annotations

import argparse
import gc
import json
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
    compute_video_metrics,
    decode_flux2_latents_to_pil,
    encode_image_to_flux2_latents,
    load_davis_frames,
    make_img_ids,
    save_comparison_gif,
)
from test_flux2_roi_trimmed_fast import make_roi_img_ids


def mask_to_motion_aware_roi(
    mask_2d: torch.Tensor,
    img_w: int,
    img_h: int,
    fixed_wh: tuple[int, int] | None = None,
    prev_im: Image.Image | None = None,
    curr_im: Image.Image | None = None,
    pad_px: int = 48,
    mult: int = 16,
) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Static-size sliding ROI using FULL min/max bounds (never clips tall heads/necks!)
    + live RGB frame-diff motion guidance so fast-moving subjects never exit the box!
    """
    H_l, W_l = mask_2d.shape[2], mask_2d.shape[3]
    sx, sy = img_w / W_l, img_h / H_l
    m = mask_2d[0, 0] > 0.5
    ys, xs = torch.nonzero(m, as_tuple=True)
    if len(ys) == 0:
        rw, rh = fixed_wh if fixed_wh is not None else (img_w, img_h)
        return (0, 0, rw, rh), (rw, rh)

    xs_f, ys_f = xs.float() * sx, ys.float() * sy
    if fixed_wh is None:
        # Strict min/max bounding box (with isolated 1-token outlier guard: require >=1 neighbor if count>8)
        if len(ys) > 8:
            nbr = F.conv2d(m.float()[None, None], torch.ones((1, 1, 3, 3), device=m.device), padding=1)[0, 0]
            clean = m & (nbr >= 2.0)
            if clean.sum() >= 6:
                ys, xs = torch.nonzero(clean, as_tuple=True)
                xs_f, ys_f = xs.float() * sx, ys.float() * sy
        x_lo = float(xs_f.min().item()) - pad_px
        x_hi = float(xs_f.max().item() + sx) + pad_px
        y_lo = float(ys_f.min().item()) - pad_px
        y_hi = float(ys_f.max().item() + sy) + pad_px
        rw = max(144, min(img_w, ((int(x_hi - x_lo) + mult - 1) // mult) * mult))
        rh = max(144, min(img_h, ((int(y_hi - y_lo) + mult - 1) // mult) * mult))
        fixed_wh = (rw, rh)
        cx = 0.5 * (float(xs_f.min().item()) + float(xs_f.max().item() + sx))
        cy = 0.5 * (float(ys_f.min().item()) + float(ys_f.max().item() + sy))
    else:
        rw, rh = fixed_wh
        cx = 0.5 * (float(xs_f.min().item()) + float(xs_f.max().item() + sx))
        cy = 0.5 * (float(ys_f.min().item()) + float(ys_f.max().item() + sy))
        # Motion-aware recentering using live |I_t - I_{t-1}| in a wide search window
        if prev_im is not None and curr_im is not None:
            a0 = np.asarray(prev_im, dtype=np.float32)
            a1 = np.asarray(curr_im, dtype=np.float32)
            mdiff = np.abs(a1 - a0).mean(axis=-1)  # [H, W]
            # Focus on high-motion foreground pixels (> 22 intensity diff)
            mot = (mdiff > 22.0).astype(np.float32)
            # Restrict to generous 1.4x window around previous centroid to avoid distant camera noise
            yy, xx = np.mgrid[0:img_h, 0:img_w]
            win = ((np.abs(xx - cx) <= max(rw * 0.85, 140)) & (np.abs(yy - cy) <= max(rh * 0.85, 140))).astype(np.float32)
            w_mot = mot * win
            if w_mot.sum() > 250:
                mcx = float((xx * w_mot).sum() / w_mot.sum())
                mcy = float((yy * w_mot).sum() / w_mot.sum())
                # Blend toward live moving body so rapid slides/flips stay centered!
                cx = 0.45 * cx + 0.55 * mcx
                cy = 0.45 * cy + 0.55 * mcy

    x0 = int(round((cx - rw / 2.0) / mult)) * mult
    y0 = int(round((cy - rh / 2.0) / mult)) * mult
    x0 = max(0, min(img_w - rw, x0))
    y0 = max(0, min(img_h - rh, y0))
    return (x0, y0, x0 + rw, y0 + rh), fixed_wh


@torch.no_grad()
def extract_fg_anchor_kv(transformer, vae, kv_cache, anc_im, orig_f0, emb, tid, device, dtype):
    """Extract Zero-Recompute Masked Foreground Anchor K/V strictly on edited pixels of Frame 0 (NO 3x3 jeans bleed!)."""
    t0 = time.perf_counter()
    diff0 = np.abs(np.asarray(anc_im, dtype=np.float32) - np.asarray(orig_f0, dtype=np.float32)).mean(axis=-1)
    diff0_lat = F.avg_pool2d(torch.from_numpy(diff0)[None, None], kernel_size=16, stride=16)  # [1, 1, 24, 24]
    d_max = float(diff0_lat.max().item())
    thr = max(14.0, 0.22 * d_max)
    m0_tight_2d = (diff0_lat >= thr).float().to(device)
    if m0_tight_2d.sum() < 12:
        thr = float(torch.quantile(diff0_lat.flatten(), 0.88))
        m0_tight_2d = (diff0_lat >= thr).float().to(device)
    # Keep anchor tokens TIGHT (no 3x3 dilation so neighboring jeans/arms never leak into FG anchor KV!)
    m0_flat = m0_tight_2d.reshape(-1) > 0.5
    z_a0, _ = encode_image_to_flux2_latents(vae, anc_im, device, dtype)
    anc_ids = make_img_ids(24, 24, 20, device)
    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = int(m0_flat.sum())
    _ = transformer(
        hidden_states=torch.cat([torch.zeros((1, 1, 128), device=device, dtype=dtype), z_a0[:, m0_flat, :]], 1),
        timestep=torch.tensor([1.0], device=device, dtype=dtype),
        guidance=None,
        encoder_hidden_states=emb,
        txt_ids=tid,
        img_ids=torch.cat([make_img_ids(1, 1, 0, device), anc_ids[:, m0_flat, :]], 1),
        return_dict=False,
    )
    fg_kv = (
        {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.double_kv.items()},
        {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.single_kv.items()},
    )
    kv_cache.clear()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return fg_kv, m0_tight_2d, int(m0_flat.sum()), time.perf_counter() - t0


CLIPS = [
    {
        "name": "lucia",
        "stride": 2,
        "prompt": "Change her black dress into a bright crimson red floral summer dress with white flowers, keeping her pose, yellow backpack, face, and park background unchanged.",
    },
    {
        "name": "breakdance",
        "stride": 2,
        "prompt": "Change the breakdancer's red hoodie into a shiny electric blue jacket, keeping his jeans, pose, the crowd, and street buildings unchanged.",
    },
    {
        "name": "car-roundabout",
        "stride": 2,
        "prompt": "Change the dark gray car into a glossy bright yellow sports SUV with black racing stripes, keeping the road, buildings, and other cars unchanged.",
    },
    {
        "name": "blackswan",
        "stride": 2,
        "prompt": "Change the black swan into a snowy white swan wearing a small golden crown on its head, keeping the pond water, ripples, and green bushes unchanged.",
    },
]


@torch.no_grad()
def encode_all_trimmed_prompts(model_dir: Path, clips: list[dict], out_dir: Path, device: torch.device, dtype: torch.dtype):
    """Encode & trim all prompts in one Qwen3 load, then free Qwen3 completely."""
    results = {}
    missing = [c for c in clips if not (out_dir / f"prompt_trim_{c['name']}.pt").exists()]
    if missing:
        print(f"[Qwen3] Loading Qwen3-4B once to encode {len(missing)} trimmed prompts...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        lm = Qwen3ForCausalLM.from_pretrained(model_dir / "text_encoder", torch_dtype=dtype).to(device).eval()
        for c in missing:
            messages = [{"role": "user", "content": c["prompt"]}]
            formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            real_len = int(tok(formatted, return_tensors="pt", truncation=True, max_length=256).input_ids.shape[1])
            trim_len = ((real_len + 7) // 8) * 8
            inp = tok(formatted, return_tensors="pt", padding="max_length", truncation=True, max_length=trim_len).to(device)
            hs = lm(input_ids=inp.input_ids, attention_mask=inp.attention_mask, output_hidden_states=True).hidden_states
            stacked = torch.stack([hs[9], hs[18], hs[27]], dim=1)
            B, C, L, D = stacked.shape
            emb = stacked.permute(0, 2, 1, 3).reshape(B, L, C * D).to(dtype).cpu()
            tid = Flux2KleinPipeline._prepare_text_ids(emb).cpu()
            torch.save({"emb": emb, "tid": tid, "real_len": real_len, "trim_len": trim_len}, out_dir / f"prompt_trim_{c['name']}.pt")
            print(f"  {c['name']}: {real_len} real -> {trim_len} tokens ({256/trim_len:.1f}x smaller)", flush=True)
        del lm, tok
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    for c in clips:
        results[c["name"]] = torch.load(out_dir / f"prompt_trim_{c['name']}.pt", map_location="cpu", weights_only=False)
    return results


def build_tight_soft_mask(z_final: torch.Tensor, z_src: torch.Tensor, H_r: int, W_r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Tight continuous alpha mask from actual latent edit delta — NO 3x3 box dilation!
    Eliminates background VAE halo while keeping edited object edges crisp & smooth.
    """
    delta = (z_final.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(H_r, W_r)
    d_max = float(delta.max().item())
    if d_max < 1e-4:
        z = torch.zeros((1, 1, H_r, W_r), device=z_final.device)
        return z, z
    # Adaptive noise floor from lower 60% of tokens (background tokens have ~0 delta)
    flat_sorted = torch.sort(delta.reshape(-1)).values
    bg_slice = flat_sorted[: max(1, int(0.60 * flat_sorted.numel()))]
    bg_med = float(bg_slice.median().item())
    bg_std = float(bg_slice.std().item()) if bg_slice.numel() > 1 else 0.0
    lo = max(bg_med + 1.5 * bg_std, 0.22 * d_max)
    hi = max(lo + 0.12 * d_max, 0.45 * d_max)
    soft = torch.clamp((delta - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    # Mild 3x3 average smoothing ONLY on continuous alpha (never inflates far into background)
    soft_4d = soft.reshape(1, 1, H_r, W_r)
    bin_4d = (soft_4d > 0.35).float()
    return soft_4d, bin_4d


def paste_roi_zero_halo(full_orig: Image.Image, roi_pred: Image.Image, soft_mask_2d: torch.Tensor, box: tuple[int, int, int, int]) -> Image.Image:
    """Composite ROI edited output with tight continuous soft alpha (radius=2.5px) + 8px ROI-border fade."""
    x0, y0, x1, y1 = box
    rw, rh = x1 - x0, y1 - y0
    m_np = (soft_mask_2d[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    m_pil = Image.fromarray(m_np).resize((rw, rh), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=2.5))
    alpha = np.asarray(m_pil, dtype=np.float32) / 255.0
    # Suppress tiny residual < 0.04 so unedited background stays 100.0% bit-exact!
    alpha = np.where(alpha < 0.04, 0.0, alpha)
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


@torch.no_grad()
def run_roi_v2_frame(
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    kv_cache: BidirectionalRefKVCache,
    scheduler_cfg: dict,
    full_im: Image.Image,
    box: tuple[int, int, int, int],
    emb: torch.Tensor,
    tid: torch.Tensor,
    eps_full_grid: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 2,
    k_act_fixed: int | None = None,
    fg_kv=None,
):
    x0, y0, x1, y1 = box
    h_off, w_off = y0 // 16, x0 // 16
    roi_im = full_im.crop(box)

    if device.type == "mps":
        torch.mps.synchronize()
    t_all0 = time.perf_counter()

    z_src, (H_r, W_r) = encode_image_to_flux2_latents(vae, roi_im, device, dtype)
    N_r = H_r * W_r
    eps_crop = eps_full_grid[:, :, h_off : h_off + H_r, w_off : w_off + W_r]
    eps_seq = Flux2KleinPipeline._pack_latents(eps_crop).to(device=device, dtype=dtype)

    lat_ids = make_roi_img_ids(H_r, W_r, 0, h_off, w_off, device)
    src_ids = make_roi_img_ids(H_r, W_r, 10, h_off, w_off, device)

    if device.type == "mps":
        torch.mps.synchronize()
    t_dit0 = time.perf_counter()

    sched = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = compute_empirical_mu(image_seq_len=N_r, num_steps=num_steps)
    timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
    ss = sched.sigmas.to(device)
    latents = eps_seq.clone()

    # Step 0 inside ROI (extract Ref KV of live ROI)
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

    # Tight Static-K active token selection inside ROI
    diff0 = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
    if k_act_fixed is None:
        # Frame 0 full-frame: generous top-35% so large objects + added accessories (crowns, etc.) render 100% cleanly!
        k_act = max(32, min(N_r, int(round(N_r * 0.35))))
    else:
        k_act = max(32, min(N_r, k_act_fixed))
    top_idx = torch.topk(diff0, k_act).indices
    mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
    mask_flat[top_idx] = True
    latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]

    # Zero-recompute FG Anchor E_0[M_0] K/V injection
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

    # Tight continuous soft alpha from actual denoised latent delta (ZERO 3x3 box halo!)
    soft_mask_2d, bin_mask_2d = build_tight_soft_mask(latents, z_src, H_r, W_r)
    roi_pred = decode_flux2_latents_to_pil(vae, latents, H_r, W_r)
    full_pred = paste_roi_zero_halo(full_im, roi_pred, soft_mask_2d, box)

    if device.type == "mps":
        torch.mps.synchronize()
    tot_s = time.perf_counter() - t_all0

    full_bin_2d = torch.zeros((1, 1, full_im.height // 16, full_im.width // 16), device=device)
    full_bin_2d[:, :, h_off : h_off + H_r, w_off : w_off + W_r] = bin_mask_2d
    roi_area_pct = (N_r / float((full_im.height // 16) * (full_im.width // 16))) * 100.0
    if device.type == "mps":
        torch.mps.empty_cache()
    return full_pred, full_bin_2d, {
        "dit_s": dit_s,
        "tot_s": tot_s,
        "roi_pct": roi_area_pct,
        "roi_tokens": N_r,
        "active_tokens": k_act,
        "fg_tokens": int(bin_mask_2d.sum().item()),
    }


def make_strip(orig: list[Image.Image], edits: list[Image.Image], title_top: str, title_bot: str, out_path: Path):
    tw, th = 224, 224
    hh = 26
    n = len(orig)
    canvas = Image.new("RGB", (tw * n, (th + hh) * 2), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    for r_i, (label, imgs, col) in enumerate([(title_top, orig, (220, 230, 245)), (title_bot, edits, (110, 240, 175))]):
        y0 = r_i * (th + hh)
        draw.rectangle([0, y0, tw * n, y0 + hh], fill=(22, 27, 38))
        draw.text((8, y0 + 6), label, fill=col)
        for i, im in enumerate(imgs):
            canvas.paste(im.resize((tw, th), Image.LANCZOS), (i * tw, y0 + hh))
    canvas.save(out_path, quality=94)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="*", default=None, help="Subset of clip names to run")
    args = parser.parse_args()

    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
    OUT_DIR = ROOT / "results/flux2_roi_v2_multiclip"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")
    device = torch.device("mps")
    dtype = torch.bfloat16

    run_clips = [c for c in CLIPS if args.clips is None or c["name"] in args.clips]
    prompts = encode_all_trimmed_prompts(MODEL_DIR, run_clips, OUT_DIR, device, dtype)

    print("[Model] Loading FLUX.2-klein-4B Transformer + VAE on M2 MPS...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}

    eps_full_grid = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    metrics_path = OUT_DIR / "metrics_roi_v2_4clips.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    for clip in run_clips:
        name = clip["name"]
        print(f"\n==================== CLIP: {name} ====================", flush=True)
        frames = load_davis_frames(ROOT / f"data/DAVIS/JPEGImages/480p/{name}", num_frames=10, stride=clip["stride"], size=384)
        emb = prompts[name]["emb"].to(device)
        tid = prompts[name]["tid"].to(device)
        trim_len = prompts[name]["trim_len"]

        # Frame 0: Full 384x384 4-step Anchor E_0 + discover tight FG mask M_0
        anc_im, m0_bin_2d, st0 = run_roi_v2_frame(
            transformer, vae, kv_cache, sched_cfg, frames[0], (0, 0, 384, 384),
            emb, tid, eps_full_grid, device, dtype, num_steps=4, k_act_fixed=None, fg_kv=None,
        )
        m0_fg_tokens = max(24, st0["fg_tokens"])
        print(f"  [f00 Anchor 4-step] DiT={st0['dit_s']:.2f}s | tight FG tokens={m0_fg_tokens} ({m0_fg_tokens/576*100:.1f}%)", flush=True)

        # Extract Zero-Recompute Masked Foreground Anchor K/V from E_0[M_0] (TIGHT — no jeans/arm bleed!)
        fg_kv, m0_tight_2d, n_fg_anc, anc_kv_s = extract_fg_anchor_kv(transformer, vae, kv_cache, anc_im, frames[0], emb, tid, device, dtype)
        m0_fg_tokens = max(24, int(m0_tight_2d.sum().item()))
        print(f"  [FG Anchor KV] {n_fg_anc} anchor tokens ({m0_fg_tokens} tight FG) cached once in {anc_kv_s:.2f}s", flush=True)

        # Fixed Static Sliding ROI size using FULL min/max bounds (never clips swan head/crown!)
        box0, fixed_wh = mask_to_motion_aware_roi(m0_tight_2d, 384, 384, fixed_wh=None, pad_px=48)
        N_roi = (fixed_wh[0] // 16) * (fixed_wh[1] // 16)
        k_act_fixed = max(32, min(int(round(N_roi * 0.55)), int(round(m0_fg_tokens * 1.55))))
        print(f"  [Static ROI] wh={fixed_wh} ({N_roi/576*100:.1f}% area, {N_roi} tok) | tight static k_act={k_act_fixed} ({k_act_fixed/N_roi*100:.0f}% of ROI)", flush=True)

        outs = [anc_im]
        prev_mask = m0_tight_2d
        dit_times, tot_times = [], []
        for idx in range(1, len(frames)):
            box, _ = mask_to_motion_aware_roi(
                prev_mask, 384, 384, fixed_wh=fixed_wh, prev_im=frames[idx - 1], curr_im=frames[idx]
            )
            im_t, m_t, st = run_roi_v2_frame(
                transformer, vae, kv_cache, sched_cfg, frames[idx], box,
                emb, tid, eps_full_grid, device, dtype, num_steps=2, k_act_fixed=k_act_fixed, fg_kv=fg_kv,
            )
            outs.append(im_t)
            if m_t.sum() >= 12:
                prev_mask = m_t
            dit_times.append(st["dit_s"])
            tot_times.append(st["tot_s"])
            print(f"  [f{idx:02d}] box={box} | DiT={st['dit_s']:.2f}s | E2E={st['tot_s']:.2f}s | fg={st['fg_tokens']} tok", flush=True)

        m = compute_video_metrics(frames, outs)
        m["steady_dit_s"] = round(float(np.mean(dit_times)), 2)
        m["steady_e2e_s"] = round(float(np.mean(tot_times)), 2)
        m["speedup_vs_dense_28_34s"] = round(28.34 / float(np.mean(dit_times)), 2)
        m["roi_wh"] = list(fixed_wh)
        m["roi_area_pct"] = round(N_roi / 576.0 * 100.0, 1)
        m["k_act_tokens"] = k_act_fixed
        m["fg_anchor_tokens"] = n_fg_anc
        m["trim_text_tokens"] = trim_len
        all_metrics[name] = m
        print(
            f"  ==> {name}: DiT={m['steady_dit_s']}s ({m['speedup_vs_dense_28_34s']}x) | E2E={m['steady_e2e_s']}s | "
            f"BG={m['bg_lock_psnr_db']} dB | Flicker={m['temporal_flicker_l1']} | FG Drift={m['fg_color_drift_std']}",
            flush=True,
        )

        # Save per-clip strip + GIF
        strip_p = OUT_DIR / f"roi_v2_{name}_10f.jpg"
        gif_p = OUT_DIR / f"roi_v2_{name}_10f.gif"
        title_bot = (
            f"OURS v2 ({name}) | 2-Step ROI {m['roi_area_pct']}% + TrimTxt({trim_len}) + TightMask | "
            f"DiT={m['steady_dit_s']}s ({m['speedup_vs_dense_28_34s']}x) | BG={m['bg_lock_psnr_db']}dB | Flicker={m['temporal_flicker_l1']}"
        )
        make_strip(frames, outs, f"Original DAVIS '{name}' (10 frames, 384x384)", title_bot, strip_p)
        save_comparison_gif(
            [("Original", frames), (f"Ours v2 ({m['steady_dit_s']}s)", outs)],
            gif_p,
            duration_ms=260,
        )
        Image.open(strip_p).save(ART_DIR / strip_p.name, quality=94)
        (ART_DIR / gif_p.name).write_bytes(gif_p.read_bytes())

    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    print("\n================ SELECTED CLIPS DONE! ================", flush=True)
    print(json.dumps(all_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
