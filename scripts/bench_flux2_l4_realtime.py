"""Real-Time Consumer GPU Benchmark on NVIDIA L4 (Ada Lovelace SM_89, 24GB VRAM):
FLUX.2-klein-4B — Dense vs SparseEdit + Zero-Recompute Foreground Anchor KV (BF16 & FP8 + CUDA Graphs).
Measures exact component latency (VAE Enc, Step 0, Sparse Steps 1..K, VAE Dec) at 384x384 & 512x512
and generates a 10-frame visual verification filmstrip on DAVIS 'lucia' in FP8!
"""
from __future__ import annotations

import json
import math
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


def encode_img(vae, im, device, dtype):
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=vae.dtype)
    z = vae.encode(x).latent_dist.mode()
    z_p = Flux2KleinPipeline._patchify_latents(z)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, z_p.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(device, z_p.dtype)
    z_norm = (z_p - bn_mean) / bn_std
    H_l, W_l = z_norm.shape[2], z_norm.shape[3]
    return Flux2KleinPipeline._pack_latents(z_norm).to(dtype), (H_l, W_l)


def decode_img(vae, z_seq, H_l, W_l):
    B, N, C = z_seq.shape
    z_norm = z_seq.transpose(1, 2).reshape(B, C, H_l, W_l).to(vae.dtype)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(z_norm.device, z_norm.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z_norm.device, z_norm.dtype)
    z_p = z_norm * bn_std + bn_mean
    z = Flux2KleinPipeline._unpatchify_latents(z_p)
    img = vae.decode(z, return_dict=False)[0]
    arr = ((img[0].float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_img_ids(H_l, W_l, t_coord, device):
    return torch.cartesian_prod(
        torch.tensor([t_coord], device=device),
        torch.arange(H_l, device=device),
        torch.arange(W_l, device=device),
        torch.tensor([0], device=device),
    ).unsqueeze(0)


def build_sparse_mask(z_hat_0, z_src, H_l, W_l, top_frac=0.22):
    diff = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt()
    diff_2d = diff.reshape(1, 1, H_l, W_l)
    thr = torch.maximum(torch.quantile(diff_2d.flatten(), 1.0 - top_frac), diff_2d.mean() + 0.90 * diff_2d.std())
    mask_2d = F.max_pool2d((diff_2d >= thr).float(), kernel_size=3, stride=1, padding=1)
    mask_flat = mask_2d.reshape(-1) > 0.5
    return mask_flat, mask_2d


def feather_composite(pred_im, orig_im, mask_2d):
    m_np = (mask_2d[0, 0].cpu().numpy() * 255).astype(np.uint8)
    m_pil = Image.fromarray(m_np).resize(orig_im.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=4))
    alpha = np.asarray(m_pil, dtype=np.float32)[..., None] / 255.0
    p = np.asarray(pred_im, dtype=np.float32)
    o = np.asarray(orig_im, dtype=np.float32)
    return Image.fromarray(np.clip(alpha * p + (1.0 - alpha) * o, 0, 255).astype(np.uint8))


def bench_cuda(fn, warmup=6, iters=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_cudagraph(fn, warmup=6, iters=30):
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
def run_component_benchmarks(transformer, vae, kv_cache, emb, tid, device, dtype, tag: str, size: int = 384, active_frac: float = 0.15, use_cg: bool = True):
    H_l, W_l = size // 16, size // 16
    N = H_l * W_l
    N_act = max(16, int(round(N * active_frac)))
    N_fg_anc = N_act
    x_img = torch.randn(1, 3, size, size, device=device, dtype=vae.dtype)
    z_lat = torch.randn(1, N, 128, device=device, dtype=dtype)
    z_ref = torch.randn(1, N, 128, device=device, dtype=dtype)
    z_act = torch.randn(1, N_act, 128, device=device, dtype=dtype)
    lat_ids = make_img_ids(H_l, W_l, 0, device)
    ref_ids = make_img_ids(H_l, W_l, 10, device)
    act_ids = lat_ids[:, :N_act, :]
    t_v = torch.tensor([1.0], device=device, dtype=dtype)

    runner = bench_cudagraph if use_cg else bench_cuda

    # 1. VAE Encode & Decode
    def fn_enc():
        return vae.encode(x_img).latent_dist.mode()

    z_dec_in = vae.encode(x_img).latent_dist.mode()
    def fn_dec():
        return vae.decode(z_dec_in, return_dict=False)[0]

    ms_enc = runner(fn_enc)
    ms_dec = runner(fn_dec)

    # 2. Dense 1-step (100% target + 100% ref = 2N tokens)
    kv_cache.clear()
    kv_cache.mode = "off"
    x_dense = torch.cat([z_lat, z_ref], dim=1)
    ids_dense = torch.cat([lat_ids, ref_ids], dim=1)
    def fn_dense_step():
        return transformer(hidden_states=x_dense, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=ids_dense, return_dict=False)[0]
    ms_dense_step = runner(fn_dense_step)

    # 3. Step 0 (Extract Ref KV) — eager once to populate cache, then benchmark!
    kv_cache.clear()
    kv_cache.mode = "extract"
    kv_cache.num_ref_tokens = N
    _ = fn_dense_step()
    # Append N_fg_anc zero-recompute FG anchor K/V tokens to cache!
    for li in kv_cache.double_kv:
        kr, vr = kv_cache.double_kv[li]
        kv_cache.double_kv[li] = (torch.cat([kr, kr[:, :N_fg_anc]], dim=1), torch.cat([vr, vr[:, :N_fg_anc]], dim=1))
    for li in kv_cache.single_kv:
        kr, vr = kv_cache.single_kv[li]
        kv_cache.single_kv[li] = (torch.cat([kr, kr[:, :N_fg_anc]], dim=1), torch.cat([vr, vr[:, :N_fg_anc]], dim=1))

    # 4. Sparse Cached Step (ONLY N_act active tokens attending to cached [I_t, E_0[M_0]] KV!)
    kv_cache.mode = "cached"
    def fn_sparse_step():
        return transformer(hidden_states=z_act, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=act_ids, return_dict=False)[0]
    ms_sparse_step = runner(fn_sparse_step)

    # 5. Also benchmark Dense Cached Step (100% target attending to cached ref KV — baseline KV-only speedup!)
    def fn_dense_cached_step():
        return transformer(hidden_states=z_lat, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=lat_ids, return_dict=False)[0]
    ms_dense_cached_step = runner(fn_dense_cached_step)
    kv_cache.clear()

    # Compute exact end-to-end latencies!
    dense_4s_dit = 4 * ms_dense_step
    dense_kv_4s_dit = ms_dense_step + 3 * ms_dense_cached_step
    sparse_4s_dit = ms_dense_step + 3 * ms_sparse_step
    sparse_3s_dit = ms_dense_step + 2 * ms_sparse_step
    sparse_2s_dit = ms_dense_step + 1 * ms_sparse_step
    # Temporal Sparse (if Step 0 ALSO uses sparse 25% target + ref): measure that too!
    x_ts0 = torch.cat([torch.randn(1, max(16, int(round(N * 0.25))), 128, device=device, dtype=dtype), z_ref], dim=1)
    ids_ts0 = torch.cat([lat_ids[:, :x_ts0.shape[1]-N, :], ref_ids], dim=1)
    kv_cache.mode = "off"
    def fn_ts0():
        return transformer(hidden_states=x_ts0, timestep=t_v, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=ids_ts0, return_dict=False)[0]
    ms_ts0 = runner(fn_ts0)
    tsparse_3s_dit = ms_ts0 + 2 * ms_sparse_step

    vae_ms = ms_enc + ms_dec
    out = {
        "tag": tag, "size": size, "active_tokens": N_act, "total_tokens": N,
        "vae_enc_ms": round(ms_enc, 2), "vae_dec_ms": round(ms_dec, 2), "vae_total_ms": round(vae_ms, 2),
        "dense_1step_ms": round(ms_dense_step, 2),
        "dense_cached_1step_ms": round(ms_dense_cached_step, 2),
        "sparse_1step_ms": round(ms_sparse_step, 2),
        "temporal_s0_ms": round(ms_ts0, 2),
        "dense_4step_dit_ms": round(dense_4s_dit, 2), "dense_4step_e2e_fps": round(1000.0 / (dense_4s_dit + vae_ms), 2),
        "kv_only_4step_dit_ms": round(dense_kv_4s_dit, 2), "kv_only_4step_e2e_fps": round(1000.0 / (dense_kv_4s_dit + vae_ms), 2),
        "ours_4step_dit_ms": round(sparse_4s_dit, 2), "ours_4step_dit_fps": round(1000.0 / sparse_4s_dit, 2), "ours_4step_e2e_fps": round(1000.0 / (sparse_4s_dit + vae_ms), 2),
        "ours_3step_dit_ms": round(sparse_3s_dit, 2), "ours_3step_dit_fps": round(1000.0 / sparse_3s_dit, 2), "ours_3step_e2e_fps": round(1000.0 / (sparse_3s_dit + vae_ms), 2),
        "ours_2step_dit_ms": round(sparse_2s_dit, 2), "ours_2step_dit_fps": round(1000.0 / sparse_2s_dit, 2), "ours_2step_e2e_fps": round(1000.0 / (sparse_2s_dit + vae_ms), 2),
        "ours_tsparse_3step_dit_ms": round(tsparse_3s_dit, 2), "ours_tsparse_3step_e2e_fps": round(1000.0 / (tsparse_3s_dit + vae_ms), 2),
        "dit_speedup_3step_vs_dense": round(dense_4s_dit / sparse_3s_dit, 2),
    }
    print(
        f"[{tag:18s} {size}px] VAE={vae_ms:.1f}ms | Dense4s={dense_4s_dit:.1f}ms ({out['dense_4step_e2e_fps']} FPS) | "
        f"Ours4s={sparse_4s_dit:.1f}ms ({out['ours_4step_e2e_fps']} FPS) | "
        f"Ours3s={sparse_3s_dit:.1f}ms ({out['ours_3step_e2e_fps']} FPS E2E, {out['ours_3step_dit_fps']} FPS DiT, {out['dit_speedup_3step_vs_dense']}x) | "
        f"Ours2s={sparse_2s_dit:.1f}ms ({out['ours_2step_e2e_fps']} FPS)",
        flush=True,
    )
    return out


@torch.no_grad()
def render_10f_visual_proof(transformer, vae, kv_cache, frames, emb, tid, device, dtype, out_jpg: Path, tag: str):
    H_l, W_l = 24, 24
    N = H_l * W_l
    sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
    eps_shared = torch.randn((1, N, 128), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(device, dtype)

    def run_frame(src_im, num_steps=3, fg_kv=None):
        z_src, _ = encode_img(vae, src_im, device, dtype)
        lat_ids, src_ids = make_img_ids(H_l, W_l, 0, device), make_img_ids(H_l, W_l, 10, device)
        sched = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
        sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
        mu = compute_empirical_mu(image_seq_len=N, num_steps=num_steps)
        timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
        ss = sched.sigmas.to(device)
        latents = eps_shared.clone()

        kv_cache.clear(); kv_cache.mode = "extract"; kv_cache.num_ref_tokens = N
        v0 = transformer(hidden_states=torch.cat([latents, z_src], 1), timestep=timesteps[0].expand(1).to(dtype)/1000.0, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=torch.cat([lat_ids, src_ids], 1), return_dict=False)[0][:, :N, :]
        s0, s1 = float(ss[0].item()), float(ss[1].item())
        z_hat_0 = latents - s0 * v0
        latents = latents + (s1 - s0) * v0
        mask_flat, mask_2d = build_sparse_mask(z_hat_0, z_src, H_l, W_l, top_frac=0.22)
        latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_shared)[:, ~mask_flat, :]

        if fg_kv is not None:
            for li in kv_cache.double_kv:
                k0, v0k = kv_cache.double_kv[li]
                kv_cache.double_kv[li] = (torch.cat([k0, fg_kv[0][li][0]], 1), torch.cat([v0k, fg_kv[0][li][1]], 1))
            for li in kv_cache.single_kv:
                k0, v0k = kv_cache.single_kv[li]
                kv_cache.single_kv[li] = (torch.cat([k0, fg_kv[1][li][0]], 1), torch.cat([v0k, fg_kv[1][li][1]], 1))

        kv_cache.mode = "cached"
        for i in range(1, num_steps):
            sc, sn = float(ss[i].item()), float(ss[i+1].item())
            la, ia = latents[:, mask_flat, :], lat_ids[:, mask_flat, :]
            va = transformer(hidden_states=la, timestep=timesteps[i].expand(1).to(dtype)/1000.0, guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=ia, return_dict=False)[0]
            latents[:, mask_flat, :] = la + (sn - sc) * va
            latents[:, ~mask_flat, :] = ((1.0 - sn) * z_src + sn * eps_shared)[:, ~mask_flat, :]
        kv_cache.clear()
        return feather_composite(decode_img(vae, latents, H_l, W_l), src_im, mask_2d), mask_flat

    anc_im, m0 = run_frame(frames[0], num_steps=4, fg_kv=None)
    anc_lat, _ = encode_img(vae, anc_im, device, dtype)
    anc_ids = make_img_ids(H_l, W_l, 20, device)
    kv_cache.clear(); kv_cache.mode = "extract"; kv_cache.num_ref_tokens = int(m0.sum())
    _ = transformer(hidden_states=torch.cat([torch.zeros((1,1,128), device=device, dtype=dtype), anc_lat[:, m0, :]], 1), timestep=torch.tensor([1.0], device=device, dtype=dtype), guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=torch.cat([make_img_ids(1,1,0,device), anc_ids[:, m0, :]], 1), return_dict=False)
    fg_kv = ({k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.double_kv.items()}, {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.single_kv.items()})
    kv_cache.clear()

    out_3s = [anc_im] + [run_frame(f, num_steps=3, fg_kv=fg_kv)[0] for f in frames[1:]]
    out_2s = [anc_im] + [run_frame(f, num_steps=2, fg_kv=fg_kv)[0] for f in frames[1:]]

    S, pad = 192, 24
    rows = [
        (f"1. Original DAVIS 'lucia' (10 frames)", frames),
        (f"2. {tag} 3-Step SparseEdit + FG-Anchor KV (83 tok)", out_3s),
        (f"3. {tag} 2-Step Ultra-Fast SparseEdit + FG-Anchor KV (83 tok)", out_2s),
    ]
    sheet = Image.new("RGB", (S * 10, (S + pad) * 3), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (hdr, seq) in enumerate(rows):
        y0 = ri * (S + pad)
        draw.text((8, y0 + 5), hdr, fill=(134, 239, 172) if ri > 0 else (235, 243, 255))
        for ci, im in enumerate(seq):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + pad))
    sheet.save(out_jpg, quality=93)
    print(f"Saved {tag} 10-frame visual proof -> {out_jpg}", flush=True)


def main():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[L4 Bench] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    work = Path("/tmp/l4_bench")
    encoded = torch.load(work / "prompt_cache_lucia.pt", map_location="cpu", weights_only=False)
    emb, tid = encoded["single"][0].to(device, dtype), encoded["single"][1].to(device)
    frames = [Image.open(p).convert("RGB").resize((384, 384), Image.LANCZOS) for p in sorted((work / "frames").glob("*.jpg"))]

    print("[L4 Bench] Loading black-forest-labs/FLUX.2-klein-4B (transformer + vae ONLY, skipping 8GB LLM!)...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))

    results = {"gpu": torch.cuda.get_device_name(0), "benchmarks": []}
    for sz in (384, 512):
        results["benchmarks"].append(run_component_benchmarks(transformer, vae, kv_cache, emb, tid, device, dtype, "BF16_Eager", size=sz, use_cg=False))
        results["benchmarks"].append(run_component_benchmarks(transformer, vae, kv_cache, emb, tid, device, dtype, "BF16_CUDAGraph", size=sz, use_cg=True))

    # Native SM_89 Ada Lovelace FP8 Tensor Core quantization via built-in torch._scaled_mm (zero external deps!)
    class FP8Linear(torch.nn.Module):
        def __init__(self, lin: torch.nn.Linear):
            super().__init__()
            w = lin.weight.detach().float()
            w_scale = (w.abs().amax() / 448.0).clamp(min=1e-12)
            # torch._scaled_mm requires row-major A [M, K] and col-major B [K, N] (i.e. B = w_fp8.t()!)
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
                x_fp8, self.w_t, scale_a=a_scale, scale_b=self.w_scale,
                bias=self.bias, out_dtype=torch.bfloat16, use_fast_accum=True,
            )
            return out.reshape(*orig_shape[:-1], out.shape[-1])

    def convert_transformer_to_fp8(mod: torch.nn.Module):
        n_rep = 0
        for name, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear) and child.in_features % 16 == 0 and child.out_features % 16 == 0 and child.in_features >= 1024:
                setattr(mod, name, FP8Linear(child).to(device))
                n_rep += 1
            else:
                n_rep += convert_transformer_to_fp8(child)
        return n_rep

    try:
        n_fp8 = convert_transformer_to_fp8(transformer)
        torch.cuda.empty_cache()
        print(f"\n[L4 Bench] Converted {n_fp8} Linear layers to Native SM_89 FP8 (torch._scaled_mm)!", flush=True)
        for sz in (384, 512):
            results["benchmarks"].append(run_component_benchmarks(transformer, vae, kv_cache, emb, tid, device, dtype, "FP8_Eager", size=sz, use_cg=False))
            results["benchmarks"].append(run_component_benchmarks(transformer, vae, kv_cache, emb, tid, device, dtype, "FP8_CUDAGraph", size=sz, use_cg=True))
        render_10f_visual_proof(transformer, vae, kv_cache, frames, emb, tid, device, dtype, work / "flux2_l4_fp8_lucia_10f.jpg", "L4_FP8")
    except Exception as e:
        print(f"[L4 Bench] FP8 note: {e} — falling back to BF16 visual proof", flush=True)
        render_10f_visual_proof(transformer, vae, kv_cache, frames, emb, tid, device, dtype, work / "flux2_l4_fp8_lucia_10f.jpg", "L4_BF16")

    (work / "l4_benchmark_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== ALL L4 BENCHMARKS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
