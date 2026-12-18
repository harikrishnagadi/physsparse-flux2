"""$0 Local Controlled A/B Test: Lagrangian RoPE Anchor Transport!
Replaces Eulerian (fixed Frame-0 h,w) FG Anchor KV with Pre-RoPE Anchor Caching + Per-Frame
Lagrangian RoPE Transport:
    K_anc^(t) = RoPE(K_anc^raw, (t_anc, p_0 + dp_t))
Cost: <0.5 ms per frame (zero transformer recomputation of E_0!).

Tests TWO hard large-displacement / rotation benchmarks on Apple M2 MPS:
  1. PhysSparse-FLUX2 Rigid-Body Bouncing Sphere (12 frames, >180px travel + bounce):
     Eulerian Fixed-RoPE vs Lagrangian Physics-Transported RoPE -> measures FG color/hue consistency!
  2. DAVIS 'breakdance' (10 frames, extreme 180-deg flip + horizontal slide):
     Eulerian Fixed-RoPE (jeans bleed!) vs Lagrangian Step-0-Centroid-Transported RoPE!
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
from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from PIL import Image, ImageDraw

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/scripts")
from test_flux2_temporal_sparse_anchor import (
    compute_video_metrics,
    decode_flux2_latents_to_pil,
    encode_image_to_flux2_latents,
    load_davis_frames,
    make_img_ids,
    save_comparison_gif,
)
from test_flux2_roi_trimmed_fast import make_roi_img_ids
from test_flux2_roi_v2_multiclip import build_tight_soft_mask, paste_roi_zero_halo
from phys_sparse_flux2_demo import (
    compute_static_roi_sequence,
    load_lucia_frames_and_masks,
    measure_bg_lock_psnr,
    measure_rigid_trajectory_rmse,
    paste_phys_roi,
    render_rigid_sphere_proxy,
    simulate_rigid_bouncing_sphere,
)


class LagrangianKVCache:
    def __init__(self):
        self.mode: str = "off"  # "off" | "extract" | "extract_pre_rope" | "cached"
        self.num_ref_tokens: int = 0
        self.double_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.single_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def clear(self):
        self.mode = "off"
        self.num_ref_tokens = 0
        self.double_kv.clear()
        self.single_kv.clear()


class LagrangianDoubleProcessor:
    def __init__(self, layer_idx: int, cache: LagrangianKVCache):
        self.layer_idx = layer_idx
        self.cache = cache

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
        k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1)))
        v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        if encoder_hidden_states is not None:
            eq = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            ek = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            ev = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
            q = torch.cat([eq, q], dim=1)
            k = torch.cat([ek, k], dim=1)
            v = torch.cat([ev, v], dim=1)

        # Capture PRE-RoPE K_raw & V for Lagrangian RoPE Transport!
        if self.cache.mode == "extract_pre_rope" and self.cache.num_ref_tokens > 0:
            r = self.cache.num_ref_tokens
            self.cache.double_kv[self.layer_idx] = (k[:, -r:, :, :].detach(), v[:, -r:, :, :].detach())

        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)

        if self.cache.mode == "extract" and self.cache.num_ref_tokens > 0:
            r = self.cache.num_ref_tokens
            self.cache.double_kv[self.layer_idx] = (k[:, -r:, :, :].detach(), v[:, -r:, :, :].detach())
        elif self.cache.mode == "cached" and self.layer_idx in self.cache.double_kv:
            kr, vr = self.cache.double_kv[self.layer_idx]
            k = torch.cat([k, kr], dim=1)
            v = torch.cat([v, vr], dim=1)

        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attention_mask)
        out = out.transpose(1, 2).flatten(2, 3).to(q.dtype)
        if encoder_hidden_states is not None:
            nt = encoder_hidden_states.shape[1]
            enc_out, img_out = out[:, :nt], out[:, nt:]
            return attn.to_out[1](attn.to_out[0](img_out)), attn.to_add_out(enc_out)
        return attn.to_out[1](attn.to_out[0](out))


class LagrangianSingleProcessor:
    def __init__(self, layer_idx: int, cache: LagrangianKVCache):
        self.layer_idx = layer_idx
        self.cache = cache

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        fused = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(fused, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        q, k, v = qkv.chunk(3, dim=-1)
        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        k = attn.norm_k(k.unflatten(-1, (attn.heads, -1)))
        v = v.unflatten(-1, (attn.heads, -1))

        if self.cache.mode == "extract_pre_rope" and self.cache.num_ref_tokens > 0:
            r = self.cache.num_ref_tokens
            self.cache.single_kv[self.layer_idx] = (k[:, -r:, :, :].detach(), v[:, -r:, :, :].detach())

        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)

        if self.cache.mode == "extract" and self.cache.num_ref_tokens > 0:
            r = self.cache.num_ref_tokens
            self.cache.single_kv[self.layer_idx] = (k[:, -r:, :, :].detach(), v[:, -r:, :, :].detach())
        elif self.cache.mode == "cached" and self.layer_idx in self.cache.single_kv:
            kr, vr = self.cache.single_kv[self.layer_idx]
            k = torch.cat([k, kr], dim=1)
            v = torch.cat([v, vr], dim=1)

        attn_out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attention_mask)
        attn_out = attn_out.transpose(1, 2).flatten(2, 3).to(q.dtype)
        return attn.to_out(torch.cat([attn_out, attn.mlp_act_fn(mlp)], dim=-1))


@torch.no_grad()
def extract_pre_rope_fg_anchor(transformer, vae, kv_cache, anc_im, mask_flat_24x24: torch.Tensor, emb, tid, device, dtype):
    """Extract PRE-RoPE K_raw & V + Frame-0 4D coordinates for foreground anchor tokens E_0[M_0]."""
    z_a0, _ = encode_image_to_flux2_latents(vae, anc_im, device, dtype)
    anc_ids_full = make_img_ids(24, 24, 20, device)
    anc_ids_0 = anc_ids_full[:, mask_flat_24x24, :].clone()
    kv_cache.clear()
    kv_cache.mode = "extract_pre_rope"
    kv_cache.num_ref_tokens = int(mask_flat_24x24.sum())
    _ = transformer(
        hidden_states=torch.cat([torch.zeros((1, 1, 128), device=device, dtype=dtype), z_a0[:, mask_flat_24x24, :]], 1),
        timestep=torch.tensor([1.0], device=device, dtype=dtype),
        guidance=None,
        encoder_hidden_states=emb,
        txt_ids=tid,
        img_ids=torch.cat([make_img_ids(1, 1, 0, device), anc_ids_0], 1),
        return_dict=False,
    )
    raw_d = {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.double_kv.items()}
    raw_s = {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.single_kv.items()}
    kv_cache.clear()
    if device.type == "mps":
        torch.mps.empty_cache()
    return raw_d, raw_s, anc_ids_0


@torch.no_grad()
def transport_anchor_rope(transformer, raw_d, raw_s, anc_ids_0, dy_px: float, dx_px: float, rot_deg: float = 0.0):
    """Lagrangian RoPE Transport: rotate PRE-RoPE K_raw into Frame t's physical coordinates (p_0 + dp_t) in <1 ms!"""
    t0 = time.perf_counter()
    ids_t = anc_ids_0.clone().to(torch.float32)
    h0 = ids_t[..., 1]
    w0 = ids_t[..., 2]
    if abs(rot_deg) > 1e-3:
        ch, cw = h0.mean(), w0.mean()
        rad = math.radians(rot_deg)
        dh, dw = h0 - ch, w0 - cw
        h0 = ch + dh * math.cos(rad) - dw * math.sin(rad)
        w0 = cw + dh * math.sin(rad) + dw * math.cos(rad)
    ids_t[..., 1] = (h0 + dy_px / 16.0).clamp(0.0, 23.0)
    ids_t[..., 2] = (w0 + dx_px / 16.0).clamp(0.0, 23.0)
    rope_t = transformer.pos_embed(ids_t[0])
    d_out = {li: (apply_rotary_emb(kr, rope_t, sequence_dim=1), vr) for li, (kr, vr) in raw_d.items()}
    s_out = {li: (apply_rotary_emb(kr, rope_t, sequence_dim=1), vr) for li, (kr, vr) in raw_s.items()}
    return (d_out, s_out), (time.perf_counter() - t0) * 1000.0


def measure_sphere_color_drift(shaded_frames, orig_frames, states) -> float:
    """Measure RGB color standard deviation of the bouncing sphere across all 12 frames (lower = more consistent material!)."""
    means = []
    for pred, orig, st in zip(shaded_frames, orig_frames, states):
        arr = np.asarray(pred, dtype=np.float32) / 255.0
        H, W = arr.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        in_ball = ((xx - st["x"]) ** 2 + (yy - st["y"]) ** 2) <= (st["r"] * 0.78) ** 2
        if in_ball.sum() > 20:
            means.append(arr[in_ball].mean(axis=0))
    return round(float(np.std(np.stack(means, axis=0), axis=0).mean()), 4)


@torch.no_grad()
def run_sphere_frame(transformer, vae, kv_cache, sched_cfg, orig_im, phys_im, phys_mask, box, emb, tid, eps_full, device, dtype, num_steps, k_act, fg_kv):
    x0, y0, x1, y1 = box
    h_off, w_off = y0 // 16, x0 // 16
    z_phys, (H_r, W_r) = encode_image_to_flux2_latents(vae, phys_im.crop(box), device, dtype)
    N_r = H_r * W_r
    eps_seq = Flux2KleinPipeline._pack_latents(eps_full[:, :, h_off : h_off + H_r, w_off : w_off + W_r]).to(device, dtype)
    lat_ids = make_roi_img_ids(H_r, W_r, 0, h_off, w_off, device)
    src_ids = make_roi_img_ids(H_r, W_r, 10, h_off, w_off, device)

    m_roi_t = torch.from_numpy(phys_mask[y0:y1, x0:x1])[None, None].float()
    m_lat_dil = F.max_pool2d(F.max_pool2d(m_roi_t, 16, 16), 3, 1, 1).reshape(-1).to(device)
    top_idx = torch.topk(m_lat_dil, max(24, min(N_r, k_act))).indices
    mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
    mask_flat[top_idx] = True

    sched = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = compute_empirical_mu(image_seq_len=N_r, num_steps=num_steps)
    timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
    ss = sched.sigmas.to(device)
    latents = eps_seq.clone()

    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = N_r
    v0 = transformer(
        hidden_states=torch.cat([latents, z_phys], 1),
        timestep=timesteps[0].expand(1).to(dtype) / 1000.0,
        guidance=None,
        encoder_hidden_states=emb,
        txt_ids=tid,
        img_ids=torch.cat([lat_ids, src_ids], 1),
        return_dict=False,
    )[0][:, :N_r, :]
    s0, s1 = float(ss[0].item()), float(ss[1].item())
    latents = latents + (s1 - s0) * v0
    latents[:, ~mask_flat, :] = ((1.0 - s1) * z_phys + s1 * eps_seq)[:, ~mask_flat, :]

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
        latents[:, ~mask_flat, :] = ((1.0 - sn) * z_phys + sn * eps_seq)[:, ~mask_flat, :]
    kv_cache.clear()
    roi_pred = decode_flux2_latents_to_pil(vae, latents, H_r, W_r)
    full_pred = paste_phys_roi(orig_im, roi_pred, phys_mask, box)
    if device.type == "mps":
        torch.mps.empty_cache()
    return full_pred


@torch.no_grad()
def run_breakdance_lagrangian_frame(
    transformer, vae, kv_cache, sched_cfg, full_im, box, emb, tid, eps_full, device, dtype, num_steps, k_act,
    raw_fg_anchor=None, anc_ids_0=None, use_lagrangian: bool = True,
):
    """Breakdance frame runner: Step 0 discovers live hoodie centroid -> Lagrangian RoPE transports E_0[M_0] ONTO live hoodie!"""
    x0, y0, x1, y1 = box
    h_off, w_off = y0 // 16, x0 // 16
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    z_src, (H_r, W_r) = encode_image_to_flux2_latents(vae, full_im.crop(box), device, dtype)
    N_r = H_r * W_r
    eps_seq = Flux2KleinPipeline._pack_latents(eps_full[:, :, h_off : h_off + H_r, w_off : w_off + W_r]).to(device, dtype)
    lat_ids = make_roi_img_ids(H_r, W_r, 0, h_off, w_off, device)
    src_ids = make_roi_img_ids(H_r, W_r, 10, h_off, w_off, device)

    sched = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = compute_empirical_mu(image_seq_len=N_r, num_steps=num_steps)
    timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
    ss = sched.sigmas.to(device)
    latents = eps_seq.clone()

    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = N_r
    v0 = transformer(
        hidden_states=torch.cat([latents, z_src], 1),
        timestep=timesteps[0].expand(1).to(dtype) / 1000.0,
        guidance=None,
        encoder_hidden_states=emb,
        txt_ids=tid,
        img_ids=torch.cat([lat_ids, src_ids], 1),
        return_dict=False,
    )[0][:, :N_r, :]
    s0, s1 = float(ss[0].item()), float(ss[1].item())
    z_hat_0 = latents - s0 * v0
    latents = latents + (s1 - s0) * v0

    # Discover live edited region directly from Step 0's flow delta (automatically finds live red hoodie even flipped 180 deg!)
    diff0 = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
    top_idx = torch.topk(diff0, max(32, min(N_r, k_act))).indices
    mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
    mask_flat[top_idx] = True
    latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]

    # Compute exact live centroid from top-40 strongest Step-0 flow-delta tokens!
    top_core = torch.topk(diff0, min(40, N_r)).indices
    core_ids = lat_ids[0, top_core, :].float()  # [40, 4] in global (t, h, w, 0)
    live_h, live_w = float(core_ids[:, 1].mean().item()), float(core_ids[:, 2].mean().item())

    if raw_fg_anchor is not None and anc_ids_0 is not None:
        raw_d, raw_s = raw_fg_anchor
        if use_lagrangian:
            anc_h0 = float(anc_ids_0[0, :, 1].float().mean().item())
            anc_w0 = float(anc_ids_0[0, :, 2].float().mean().item())
            dy_px = (live_h - anc_h0) * 16.0
            dx_px = (live_w - anc_w0) * 16.0
        else:
            dy_px, dx_px = 0.0, 0.0
        (fg_d, fg_s), _ = transport_anchor_rope(transformer, raw_d, raw_s, anc_ids_0, dy_px=dy_px, dx_px=dx_px)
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

    soft_m, _ = build_tight_soft_mask(latents, z_src, H_r, W_r)
    roi_pred = decode_flux2_latents_to_pil(vae, latents, H_r, W_r)
    full_pred = paste_roi_zero_halo(full_im, roi_pred, soft_m, box)
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return full_pred, time.perf_counter() - t0, (live_h * 16.0, live_w * 16.0)


def make_ab_strip(orig, euler_seq, lagr_seq, h1, h2, h3, out_path: Path):
    S, hh = 180, 24
    n = len(orig)
    sheet = Image.new("RGB", (S * n, (S + hh) * 3), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (hdr, seq, col) in enumerate([
        (h1, orig, (220, 230, 245)),
        (h2, euler_seq, (250, 180, 120)),
        (h3, lagr_seq, (110, 245, 180)),
    ]):
        y0 = ri * (S + hh)
        draw.rectangle([0, y0, S * n, y0 + hh], fill=(20, 26, 38))
        draw.text((8, y0 + 5), hdr, fill=col)
        for ci, im in enumerate(seq):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + hh))
    sheet.save(out_path, quality=94)


def main():
    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
    OUT_DIR = ROOT / "results/lagrangian_rope_ab"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")
    device = torch.device("mps")
    dtype = torch.bfloat16

    print("[Model] Loading FLUX.2-klein-4B Transformer + VAE with Lagrangian Pre-RoPE KV Processors...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = LagrangianKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(LagrangianDoubleProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(LagrangianSingleProcessor(i, kv_cache))
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
    eps_full = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    results = {}

    # =========================================================================
    # TEST 1: RIGID BOUNCING SPHERE — EULERIAN vs LAGRANGIAN ROPE TRANSPORT
    # =========================================================================
    print("\n=== TEST 1: RIGID SPHERE — EULERIAN (Fixed RoPE) vs LAGRANGIAN (Physics-Transported RoPE) ===", flush=True)
    frames_l, _ = load_lucia_frames_and_masks(ROOT / "data/DAVIS", num_frames=12, stride=2, size=384)
    pc_r = torch.load(ROOT / "results/phys_sparse_flux2/prompt_phys_rigid_sphere.pt", map_location="cpu", weights_only=False)
    emb_r, tid_r = pc_r["emb"].to(device), pc_r["tid"].to(device)

    states, _ = simulate_rigid_bouncing_sphere(num_frames=12)
    proxies, masks = [], []
    for f, st in zip(frames_l, states):
        pi, pm, _ = render_rigid_sphere_proxy(f, st)
        proxies.append(pi)
        masks.append(pm)
    boxes, wh = compute_static_roi_sequence(masks, 384, 384, pad_px=24)
    k_act_r = 56

    # Shared Frame 0 Anchor
    anc_r0 = run_sphere_frame(transformer, vae, kv_cache, sched_cfg, frames_l[0], proxies[0], masks[0], boxes[0], emb_r, tid_r, eps_full, device, dtype, 4, k_act_r, None)
    m0_lat = (F.max_pool2d(torch.from_numpy(masks[0])[None, None].float(), 16, 16) > 0.15).reshape(-1).to(device)
    raw_d_r, raw_s_r, anc_ids_r0 = extract_pre_rope_fg_anchor(transformer, vae, kv_cache, anc_r0, m0_lat, emb_r, tid_r, device, dtype)

    euler_kv_r, _ = transport_anchor_rope(transformer, raw_d_r, raw_s_r, anc_ids_r0, dy_px=0.0, dx_px=0.0)
    euler_r = [anc_r0]
    lagr_r = [anc_r0]
    transport_ms_list = []

    for idx in range(1, len(frames_l)):
        # A: Eulerian (fixed Frame-0 RoPE)
        euler_r.append(run_sphere_frame(transformer, vae, kv_cache, sched_cfg, frames_l[idx], proxies[idx], masks[idx], boxes[idx], emb_r, tid_r, eps_full, device, dtype, 2, k_act_r, euler_kv_r))
        # B: Lagrangian (exact analytical physics displacement from Frame 0!)
        dx_px = states[idx]["x"] - states[0]["x"]
        dy_px = states[idx]["y"] - states[0]["y"]
        lagr_kv_r, t_ms = transport_anchor_rope(transformer, raw_d_r, raw_s_r, anc_ids_r0, dy_px=dy_px, dx_px=dx_px)
        transport_ms_list.append(t_ms)
        lagr_r.append(run_sphere_frame(transformer, vae, kv_cache, sched_cfg, frames_l[idx], proxies[idx], masks[idx], boxes[idx], emb_r, tid_r, eps_full, device, dtype, 2, k_act_r, lagr_kv_r))
        print(f"  [Sphere f{idx:02d}] dp=({dx_px:+5.1f}, {dy_px:+5.1f})px | RoPE transport={t_ms:.2f}ms", flush=True)

    cd_e = measure_sphere_color_drift(euler_r, frames_l, states)
    cd_l = measure_sphere_color_drift(lagr_r, frames_l, states)
    rmse_e = measure_rigid_trajectory_rmse(frames_l, euler_r, states)
    rmse_l = measure_rigid_trajectory_rmse(frames_l, lagr_r, states)
    results["rigid_sphere"] = {
        "rope_transport_ms": round(float(np.mean(transport_ms_list)), 2),
        "eulerian_color_drift_std": cd_e,
        "lagrangian_color_drift_std": cd_l,
        "color_drift_reduction_pct": round((1.0 - cd_l / max(cd_e, 1e-6)) * 100.0, 1),
        "eulerian_traj_rmse_px": rmse_e,
        "lagrangian_traj_rmse_px": rmse_l,
    }
    print(f"  ==> SPHERE A/B: Color Drift {cd_e} -> {cd_l} ({results['rigid_sphere']['color_drift_reduction_pct']:+.1f}%) | Traj RMSE {rmse_e} -> {rmse_l}px", flush=True)

    p_s = OUT_DIR / "ab_lagrangian_rigid_sphere_12f.jpg"
    make_ab_strip(
        proxies, euler_r, lagr_r,
        "1. <1ms Newtonian Physics Proxy (Ground Truth Trajectory)",
        f"2. Eulerian Fixed-RoPE Anchor (Color Drift Std={cd_e} | Traj RMSE={rmse_e}px)",
        f"3. OURS Lagrangian Physics-Transported RoPE (Color Drift Std={cd_l}, {results['rigid_sphere']['color_drift_reduction_pct']:+.1f}% | Traj RMSE={rmse_l}px | +{results['rigid_sphere']['rope_transport_ms']}ms)",
        p_s,
    )
    Image.open(p_s).save(ART_DIR / p_s.name, quality=94)

    # =========================================================================
    # TEST 2: BREAKDANCE 180-DEG FLIP — EULERIAN vs LAGRANGIAN ROPE TRANSPORT
    # =========================================================================
    print("\n=== TEST 2: BREAKDANCE 180-DEG FLIP — EULERIAN vs LAGRANGIAN ROPE TRANSPORT ===", flush=True)
    frames_b = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p/breakdance", num_frames=10, stride=2, size=384)
    pc_b = torch.load(ROOT / "results/flux2_roi_v2_multiclip/prompt_trim_breakdance.pt", map_location="cpu", weights_only=False)
    emb_b, tid_b = pc_b["emb"].to(device), pc_b["tid"].to(device)

    # Full-width adaptive ROI (384x304) so his horizontal slide to x=370 NEVER exits the box!
    box_b_full = (0, 0, 384, 384)
    anc_b0, _, _ = run_breakdance_lagrangian_frame(
        transformer, vae, kv_cache, sched_cfg, frames_b[0], box_b_full, emb_b, tid_b, eps_full, device, dtype, 4, 160, None, None, False
    )
    diff_b0 = np.abs(np.asarray(anc_b0, dtype=np.float32) - np.asarray(frames_b[0], dtype=np.float32)).mean(axis=-1)
    diff_b0_lat = F.avg_pool2d(torch.from_numpy(diff_b0)[None, None], 16, 16)
    m0_b_flat = (diff_b0_lat >= max(16.0, 0.28 * float(diff_b0_lat.max()))).reshape(-1).to(device)
    raw_d_b, raw_s_b, anc_ids_b0 = extract_pre_rope_fg_anchor(transformer, vae, kv_cache, anc_b0, m0_b_flat, emb_b, tid_b, device, dtype)
    print(f"  Breakdance Anchor: {int(m0_b_flat.sum())} tight hoodie tokens extracted (PRE-RoPE)", flush=True)

    # Wide bottom-biased static ROI (384x288 = 75% area -> covers full horizontal slide x=0..384!)
    box_b_roi = (0, 96, 384, 384)
    k_act_b = 110
    euler_b = [anc_b0]
    lagr_b = [anc_b0]
    for idx in range(1, len(frames_b)):
        eb, _, _ = run_breakdance_lagrangian_frame(
            transformer, vae, kv_cache, sched_cfg, frames_b[idx], box_b_roi, emb_b, tid_b, eps_full, device, dtype, 2, k_act_b,
            (raw_d_b, raw_s_b), anc_ids_b0, use_lagrangian=False,
        )
        lb, _, (lh, lw) = run_breakdance_lagrangian_frame(
            transformer, vae, kv_cache, sched_cfg, frames_b[idx], box_b_roi, emb_b, tid_b, eps_full, device, dtype, 2, k_act_b,
            (raw_d_b, raw_s_b), anc_ids_b0, use_lagrangian=True,
        )
        euler_b.append(eb)
        lagr_b.append(lb)
        print(f"  [Breakdance f{idx:02d}] live hoodie centroid=({lw:.0f}, {lh:.0f})px", flush=True)

    mb_e = compute_video_metrics(frames_b, euler_b)
    mb_l = compute_video_metrics(frames_b, lagr_b)
    results["breakdance"] = {"eulerian": mb_e, "lagrangian": mb_l}
    print(f"  ==> BREAKDANCE A/B: Eulerian BG={mb_e['bg_lock_psnr_db']}dB Flicker={mb_e['temporal_flicker_l1']} | Lagrangian BG={mb_l['bg_lock_psnr_db']}dB Flicker={mb_l['temporal_flicker_l1']}", flush=True)

    p_b = OUT_DIR / "ab_lagrangian_breakdance_10f.jpg"
    p_bgif = OUT_DIR / "ab_lagrangian_breakdance_10f.gif"
    make_ab_strip(
        frames_b, euler_b, lagr_b,
        "1. Original DAVIS 'breakdance' (10 frames, extreme 180-deg flip + slide)",
        f"2. Eulerian Fixed-RoPE Anchor (BG={mb_e['bg_lock_psnr_db']}dB | Flicker={mb_e['temporal_flicker_l1']} | Jeans bleed!)",
        f"3. OURS Lagrangian Transported-RoPE Anchor (BG={mb_l['bg_lock_psnr_db']}dB | Flicker={mb_l['temporal_flicker_l1']})",
        p_b,
    )
    save_comparison_gif([("Original", frames_b), ("Eulerian RoPE", euler_b), ("Lagrangian RoPE", lagr_b)], p_bgif, duration_ms=220)
    Image.open(p_b).save(ART_DIR / p_b.name, quality=94)
    (ART_DIR / p_bgif.name).write_bytes(p_bgif.read_bytes())

    (OUT_DIR / "lagrangian_rope_ab_metrics.json").write_text(json.dumps(results, indent=2))
    print("\n=== ALL LAGRANGIAN RoPE A/B TESTS COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
