"""Real-Time Consumer GPU Benchmark (v2) — NVIDIA L4 / RTX 4090 / RTX 5090 (SM_89+ FP8 + CUDA Graphs):
FLUX.2-klein-4B — Zero-Halo 2-Step Static Sliding ROI + Trimmed Qwen3 Text (48 tok) + Zero-Recompute FG Anchor KV.

Benchmarks exact CUDA-Graph latency & FPS across:
  1. Baseline Dense 4-Step Full 384x384 (256 txt vs 48 txt)
  2. v2 'lucia' Static ROI (160x272 = 29.5% area, k_act=86, fg_anc=98, 48 txt) — BF16 & Native SM_89 FP8
  3. v2 'car-roundabout' Static ROI (368x192 = 47.9% area, k_act=144, fg_anc=155, 40 txt) — FP8
  4. v2 Full-Frame 384x384 (100% area, k_act=144, 48 txt) — FP8
  5. v2 HD 512x512 ROI (288x288 = 31.6% area, k_act=144, 48 txt) — FP8
  6. Real 10-Frame End-to-End Video Render on DAVIS 'lucia' in Native FP8 (measures real wall-clock FPS + saves visual proof!)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from PIL import Image, ImageDraw, ImageFilter


class BidirectionalRefKVCache:
    def __init__(self):
        self.mode: str = "off"
        self.num_ref_tokens: int = 0
        self.double_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.single_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def clear(self):
        self.mode = "off"
        self.num_ref_tokens = 0
        self.double_kv.clear()
        self.single_kv.clear()


class SparseDoubleRefKVProcessor:
    def __init__(self, layer_idx: int, cache: BidirectionalRefKVCache):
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


class SparseSingleRefKVProcessor:
    def __init__(self, layer_idx: int, cache: BidirectionalRefKVCache):
        self.layer_idx = layer_idx
        self.cache = cache

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        fused = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(fused, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        q, k, v = qkv.chunk(3, dim=-1)
        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        k = attn.norm_k(k.unflatten(-1, (attn.heads, -1)))
        v = v.unflatten(-1, (attn.heads, -1))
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


class FP8Linear(torch.nn.Module):
    """Dependency-free Native SM_89+ FP8 Tensor Core Linear via torch._scaled_mm."""

    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        w_scale = (w.abs().amax() / 448.0).clamp(min=1e-12)
        w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.register_buffer("w_t", w_fp8.t())
        self.register_buffer("w_scale", w_scale.to(torch.float32))
        self.bias = lin.bias.detach().to(torch.bfloat16) if lin.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        a_scale = (x2d.abs().amax().float() / 448.0).clamp(min=1e-12)
        x_fp8 = (x2d.float() / a_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.w_t,
            scale_a=a_scale,
            scale_b=self.w_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.reshape(*orig_shape[:-1], out.shape[-1])


def convert_to_fp8(mod: torch.nn.Module, device: torch.device) -> int:
    n_rep = 0
    for name, child in list(mod.named_children()):
        if isinstance(child, torch.nn.Linear) and child.in_features % 16 == 0 and child.out_features % 16 == 0 and child.in_features >= 1024:
            setattr(mod, name, FP8Linear(child).to(device))
            n_rep += 1
        else:
            n_rep += convert_to_fp8(child, device)
    return n_rep


def make_roi_img_ids(H_l: int, W_l: int, t_coord: int, h_off: int, w_off: int, device: torch.device) -> torch.Tensor:
    return torch.cartesian_prod(
        torch.tensor([t_coord], device=device),
        torch.arange(h_off, h_off + H_l, device=device),
        torch.arange(w_off, w_off + W_l, device=device),
        torch.tensor([0], device=device),
    ).unsqueeze(0)


def encode_img(vae, im: Image.Image, device: torch.device, dtype: torch.dtype):
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=vae.dtype)
    z = vae.encode(x).latent_dist.mode()
    z_p = Flux2KleinPipeline._patchify_latents(z)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, z_p.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(device, z_p.dtype)
    z_norm = (z_p - bn_mean) / bn_std
    H_l, W_l = z_norm.shape[2], z_norm.shape[3]
    return Flux2KleinPipeline._pack_latents(z_norm).to(dtype), (H_l, W_l)


def decode_img(vae, z_seq: torch.Tensor, H_l: int, W_l: int) -> Image.Image:
    B, N, C = z_seq.shape
    z_norm = z_seq.transpose(1, 2).reshape(B, C, H_l, W_l).to(vae.dtype)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(z_norm.device, z_norm.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z_norm.device, z_norm.dtype)
    z_p = z_norm * bn_std + bn_mean
    z = Flux2KleinPipeline._unpatchify_latents(z_p)
    img = vae.decode(z, return_dict=False)[0]
    arr = ((img[0].float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def bench_cudagraph(fn, warmup: int = 8, iters: int = 40) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            _ = fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


@torch.no_grad()
def bench_roi_operating_point(
    transformer,
    vae,
    kv_cache: BidirectionalRefKVCache,
    emb_full: torch.Tensor,
    tid_full: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    roi_w: int,
    roi_h: int,
    k_act: int,
    n_fg_anc: int,
    txt_len: int,
    full_size: int = 384,
):
    H_r, W_r = roi_h // 16, roi_w // 16
    N_r = H_r * W_r
    emb = emb_full[:, :txt_len, :].contiguous()
    tid = tid_full[:, :txt_len, :].contiguous()

    x_roi = torch.randn(1, 3, roi_h, roi_w, device=device, dtype=vae.dtype)
    z_lat = torch.randn(1, N_r, 128, device=device, dtype=dtype)
    z_ref = torch.randn(1, N_r, 128, device=device, dtype=dtype)
    z_act = torch.randn(1, k_act, 128, device=device, dtype=dtype)
    lat_ids = make_roi_img_ids(H_r, W_r, 0, 0, 0, device)
    ref_ids = make_roi_img_ids(H_r, W_r, 10, 0, 0, device)
    act_ids = lat_ids[:, :k_act, :]
    t_v = torch.tensor([1.0], device=device, dtype=dtype)

    # 1. ROI VAE Encode + Decode (CUDA Graphed)
    ms_vae_enc = bench_cudagraph(lambda: vae.encode(x_roi).latent_dist.mode())
    z_dec_in = vae.encode(x_roi).latent_dist.mode()
    ms_vae_dec = bench_cudagraph(lambda: vae.decode(z_dec_in, return_dict=False)[0])
    ms_vae = ms_vae_enc + ms_vae_dec

    # 2. Step 0 inside Static ROI (2 * N_r image tokens + txt_len text tokens)
    kv_cache.clear()
    kv_cache.mode = "off"
    x_s0 = torch.cat([z_lat, z_ref], dim=1)
    ids_s0 = torch.cat([lat_ids, ref_ids], dim=1)
    ms_step0 = bench_cudagraph(
        lambda: transformer(
            hidden_states=x_s0, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=ids_s0, return_dict=False
        )[0]
    )

    # Populate KV cache with [N_r live ROI ref tokens + n_fg_anc zero-recompute FG anchor tokens]
    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = N_r
    _ = transformer(hidden_states=x_s0, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=ids_s0, return_dict=False)
    for li in kv_cache.double_kv:
        kr, vr = kv_cache.double_kv[li]
        pad_k = kr[:, :1].expand(-1, n_fg_anc, -1, -1).contiguous()
        pad_v = vr[:, :1].expand(-1, n_fg_anc, -1, -1).contiguous()
        kv_cache.double_kv[li] = (torch.cat([kr, pad_k], dim=1), torch.cat([vr, pad_v], dim=1))
    for li in kv_cache.single_kv:
        kr, vr = kv_cache.single_kv[li]
        pad_k = kr[:, :1].expand(-1, n_fg_anc, -1, -1).contiguous()
        pad_v = vr[:, :1].expand(-1, n_fg_anc, -1, -1).contiguous()
        kv_cache.single_kv[li] = (torch.cat([kr, pad_k], dim=1), torch.cat([vr, pad_v], dim=1))

    # 3. Sparse Step 1 (ONLY k_act active tokens attending to [N_r + n_fg_anc] cached KV + txt_len text!)
    kv_cache.mode = "cached"
    ms_sparse = bench_cudagraph(
        lambda: transformer(
            hidden_states=z_act, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=act_ids, return_dict=False
        )[0]
    )
    kv_cache.clear()

    dit_2s = ms_step0 + ms_sparse
    e2e_2s = dit_2s + ms_vae
    dit_3s = ms_step0 + 2.0 * ms_sparse
    e2e_3s = dit_3s + ms_vae
    area_pct = round((roi_w * roi_h) / float(full_size * full_size) * 100.0, 1)

    res = {
        "name": name,
        "full_size": full_size,
        "roi_wh": [roi_w, roi_h],
        "roi_area_pct": area_pct,
        "txt_len": txt_len,
        "k_act": k_act,
        "fg_anc": n_fg_anc,
        "vae_enc_ms": round(ms_vae_enc, 2),
        "vae_dec_ms": round(ms_vae_dec, 2),
        "vae_total_ms": round(ms_vae, 2),
        "step0_ms": round(ms_step0, 2),
        "sparse_step1_ms": round(ms_sparse, 2),
        "dit_2step_ms": round(dit_2s, 2),
        "dit_2step_fps": round(1000.0 / dit_2s, 2),
        "e2e_2step_ms": round(e2e_2s, 2),
        "e2e_2step_fps": round(1000.0 / e2e_2s, 2),
        "e2e_2step_fastvae_fps": round(1000.0 / (dit_2s + 4.0), 2),
        "dit_3step_ms": round(dit_3s, 2),
        "e2e_3step_fps": round(1000.0 / e2e_3s, 2),
    }
    print(
        f"[{name:30s}] ROI={roi_w}x{roi_h} ({area_pct:5.1f}%) txt={txt_len:3d} | "
        f"S0={ms_step0:6.2f}ms + S1={ms_sparse:5.2f}ms = DiT {dit_2s:6.2f}ms ({res['dit_2step_fps']:5.2f} FPS) | "
        f"VAE={ms_vae:5.2f}ms | E2E={e2e_2s:6.2f}ms -> {res['e2e_2step_fps']:5.2f} FPS (FastVAE: {res['e2e_2step_fastvae_fps']:5.2f} FPS)",
        flush=True,
    )
    return res


def build_tight_soft_mask(z_final: torch.Tensor, z_src: torch.Tensor, H_r: int, W_r: int):
    delta = (z_final.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(H_r, W_r)
    d_max = float(delta.max().item())
    if d_max < 1e-4:
        z = torch.zeros((1, 1, H_r, W_r), device=z_final.device)
        return z, z
    flat_sorted = torch.sort(delta.reshape(-1)).values
    bg_slice = flat_sorted[: max(1, int(0.60 * flat_sorted.numel()))]
    bg_med = float(bg_slice.median().item())
    bg_std = float(bg_slice.std().item()) if bg_slice.numel() > 1 else 0.0
    lo = max(bg_med + 1.5 * bg_std, 0.22 * d_max)
    hi = max(lo + 0.12 * d_max, 0.45 * d_max)
    soft = torch.clamp((delta - lo) / max(hi - lo, 1e-5), 0.0, 1.0).reshape(1, 1, H_r, W_r)
    return soft, (soft > 0.35).float()


def paste_roi_zero_halo(full_orig: Image.Image, roi_pred: Image.Image, soft_mask_2d: torch.Tensor, box: tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = box
    rw, rh = x1 - x0, y1 - y0
    m_np = (soft_mask_2d[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    m_pil = Image.fromarray(m_np).resize((rw, rh), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=2.5))
    alpha = np.asarray(m_pil, dtype=np.float32) / 255.0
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
    out[y0:y1, x0:x1] = np.clip(alpha[..., None] * p + (1.0 - alpha[..., None]) * out[y0:y1, x0:x1], 0, 255)
    return Image.fromarray(out.astype(np.uint8))


@torch.no_grad()
def run_real_10f_lucia_fp8_proof(transformer, vae, kv_cache, frames, emb, tid, device, dtype, out_jpg: Path):
    """Run real end-to-end 10-frame v2 edit on DAVIS lucia in FP8 and save visual proof + wall-clock timings."""
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
    eps_full = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    def run_frame(full_im, box, num_steps, k_act, fg_kv=None):
        x0, y0, x1, y1 = box
        h_off, w_off = y0 // 16, x0 // 16
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        z_src, (H_r, W_r) = encode_img(vae, full_im.crop(box), device, dtype)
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

        torch.cuda.synchronize()
        td0 = time.perf_counter()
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
        diff0 = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
        top_idx = torch.topk(diff0, min(N_r, k_act)).indices
        mask_flat = torch.zeros((N_r,), dtype=torch.bool, device=device)
        mask_flat[top_idx] = True
        latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]

        if fg_kv is not None:
            for li in kv_cache.double_kv:
                k0, v0k = kv_cache.double_kv[li]
                kv_cache.double_kv[li] = (torch.cat([k0, fg_kv[0][li][0]], 1), torch.cat([v0k, fg_kv[0][li][1]], 1))
            for li in kv_cache.single_kv:
                k0, v0k = kv_cache.single_kv[li]
                kv_cache.single_kv[li] = (torch.cat([k0, fg_kv[1][li][0]], 1), torch.cat([v0k, fg_kv[1][li][1]], 1))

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
        torch.cuda.synchronize()
        dit_ms = (time.perf_counter() - td0) * 1000.0

        soft_m, _ = build_tight_soft_mask(latents, z_src, H_r, W_r)
        roi_pred = decode_img(vae, latents, H_r, W_r)
        full_pred = paste_roi_zero_halo(full_im, roi_pred, soft_m, box)
        torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return full_pred, dit_ms, e2e_ms

    # Frame 0 Anchor
    anc_im, _, _ = run_frame(frames[0], (0, 0, 384, 384), num_steps=4, k_act=128, fg_kv=None)
    diff0 = np.abs(np.asarray(anc_im, dtype=np.float32) - np.asarray(frames[0], dtype=np.float32)).mean(axis=-1)
    diff0_lat = F.avg_pool2d(torch.from_numpy(diff0)[None, None], kernel_size=16, stride=16)
    m0_flat = (diff0_lat >= max(16.0, float(torch.quantile(diff0_lat.flatten(), 0.85)))).reshape(-1).to(device)
    z_a0, _ = encode_img(vae, anc_im, device, dtype)
    anc_ids = make_roi_img_ids(24, 24, 20, 0, 0, device)
    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = int(m0_flat.sum())
    _ = transformer(
        hidden_states=torch.cat([torch.zeros((1, 1, 128), device=device, dtype=dtype), z_a0[:, m0_flat, :]], 1),
        timestep=torch.tensor([1.0], device=device, dtype=dtype),
        guidance=None,
        encoder_hidden_states=emb,
        txt_ids=tid,
        img_ids=torch.cat([make_roi_img_ids(1, 1, 0, 0, 0, device), anc_ids[:, m0_flat, :]], 1),
        return_dict=False,
    )
    fg_kv = (
        {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.double_kv.items()},
        {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.single_kv.items()},
    )
    kv_cache.clear()

    # Exact lucia v2 ROI box (160x272 = 29.5% area, k_act=86)
    box = (64, 96, 224, 368)
    # Warmup 2 eager frames
    for _ in range(2):
        _ = run_frame(frames[1], box, num_steps=2, k_act=86, fg_kv=fg_kv)

    outs = [anc_im]
    dits, e2es = [], []
    for f in frames[1:]:
        pred, d_ms, e_ms = run_frame(f, box, num_steps=2, k_act=86, fg_kv=fg_kv)
        outs.append(pred)
        dits.append(d_ms)
        e2es.append(e_ms)

    S, hh = 200, 26
    sheet = Image.new("RGB", (S * 10, (S + hh) * 2), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)
    med_d, med_e = float(np.median(dits)), float(np.median(e2es))
    for ri, (lbl, seq, col) in enumerate([
        ("1. Original DAVIS 'lucia' (10 frames, 384x384)", frames, (220, 230, 245)),
        (f"2. L4 Native FP8 v2 (29.5% ROI, 48 txt, TightMask) | Eager DiT={med_d:.1f}ms ({1000/med_d:.2f} FPS) | E2E={med_e:.1f}ms ({1000/med_e:.2f} FPS)", outs, (120, 245, 185)),
    ]):
        y0 = ri * (S + hh)
        draw.text((8, y0 + 6), lbl, fill=col)
        for ci, im in enumerate(seq):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + hh))
    sheet.save(out_jpg, quality=94)
    print(f"[Real 10f Eager FP8 Proof] Median DiT={med_d:.1f}ms ({1000/med_d:.2f} FPS) | E2E={med_e:.1f}ms ({1000/med_e:.2f} FPS) -> {out_jpg}", flush=True)
    return {"eager_dit_ms": round(med_d, 2), "eager_e2e_ms": round(med_e, 2), "eager_e2e_fps": round(1000.0 / med_e, 2)}


def main():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[v2 GPU Bench] GPU: {gpu_name} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    work = Path("/tmp/l4_v2_bench")
    pc = torch.load(work / "prompt_trim_lucia.pt", map_location="cpu", weights_only=False)
    emb_48, tid_48 = pc["emb"].to(device, dtype), pc["tid"].to(device)
    # Build padded 256-token tensor for baseline comparison
    emb_256 = torch.cat([emb_48, torch.zeros((1, 256 - emb_48.shape[1], emb_48.shape[2]), device=device, dtype=dtype)], dim=1)
    tid_256 = Flux2KleinPipeline._prepare_text_ids(emb_256).to(device)
    frames = [Image.open(p).convert("RGB").resize((384, 384), Image.LANCZOS) for p in sorted((work / "frames").glob("*.jpg"))]

    print("[v2 GPU Bench] Loading black-forest-labs/FLUX.2-klein-4B (transformer + vae only)...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))

    out = {"gpu": gpu_name, "bf16_cudagraph": [], "fp8_cudagraph": []}

    print("\n--- BF16 CUDA Graphs ---", flush=True)
    out["bf16_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_256, tid_256, device, dtype, "Baseline_Full384_Txt256", 384, 384, 86, 86, 256, 384))
    out["bf16_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_48, tid_48, device, dtype, "v2_Lucia_ROI29pct_Txt48", 160, 272, 86, 98, 48, 384))

    n_fp8 = convert_to_fp8(transformer, device)
    torch.cuda.empty_cache()
    print(f"\n--- Native SM_89 FP8 ({n_fp8} Linear layers) + CUDA Graphs ---", flush=True)
    out["fp8_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_256, tid_256, device, dtype, "Baseline_Full384_Txt256", 384, 384, 86, 86, 256, 384))
    out["fp8_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_48, tid_48, device, dtype, "v2_Full384_100pct_Txt48", 384, 384, 144, 142, 48, 384))
    out["fp8_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_48, tid_48, device, dtype, "v2_Car_ROI48pct_Txt40", 368, 192, 144, 155, 40, 384))
    out["fp8_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_48, tid_48, device, dtype, "v2_Lucia_ROI29pct_Txt48", 160, 272, 86, 98, 48, 384))
    out["fp8_cudagraph"].append(bench_roi_operating_point(transformer, vae, kv_cache, emb_48, tid_48, device, dtype, "v2_HD512_ROI32pct_Txt48", 288, 288, 144, 128, 48, 512))

    # Also compute Dense 4-step baseline from Baseline_Full384_Txt256 step0_ms * 4
    b0 = out["fp8_cudagraph"][0]
    dense_4s_dit = round(4.0 * b0["step0_ms"], 2)
    dense_4s_e2e = round(dense_4s_dit + b0["vae_total_ms"], 2)
    out["dense_4step_fp8_baseline"] = {
        "dit_ms": dense_4s_dit,
        "e2e_ms": dense_4s_e2e,
        "e2e_fps": round(1000.0 / dense_4s_e2e, 2),
    }

    print("\n--- Real 10-Frame FP8 Visual & Eager Timing Verification ---", flush=True)
    out["real_10f_lucia_fp8"] = run_real_10f_lucia_fp8_proof(
        transformer, vae, kv_cache, frames, emb_48, tid_48, device, dtype, work / "flux2_v2_l4_fp8_lucia_10f.jpg"
    )

    (work / "l4_v2_benchmark_results.json").write_text(json.dumps(out, indent=2))
    print("\n=== ALL v2 GPU BENCHMARKS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
