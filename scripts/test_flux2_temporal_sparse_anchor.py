"""Zero-Training Real-Time Video Editing Benchmark on FLUX.2-klein-4B (Mac M2 MPS, $0):
Controlled 3-Way Comparison on a 10-Frame Real Moving DAVIS Video Clip ('lucia'):
  1. Dense FLUX.2-klein-4B (Official Flux2KleinPipeline bidirectional attention, 100% tokens, 4 steps)
  2. Independent SparseEdit FLUX.2 (Dense Step-0 flow-delta mask + Bidirectional Ref-KV Cache + Sparse Steps 1-3)
  3. OURS: Temporal SparseEdit + Masked Foreground Anchor-KV Injection:
     - Frame 0: Generates razor-sharp Anchor E_0 & active mask M_0 (~15% tokens)
     - Frames t=1..9:
       * Step 0 (Temporal Sparse!): Uses dilated M_{t-1} (~28% tokens) instead of 100% target tokens,
         attending to live frame I_t + ONLY the edited foreground tokens E_0[M_0] (~85 tokens, zero BG pan conflict!),
         refines active mask M_t from Step-0 flow delta, and caches [I_t, E_0[M_0]] K/V!
       * Steps 1-3: Denoises ONLY refined active tokens M_t (~15-20%) with cached Ref+Anchor K/V!
       * Exact linear rectified-flow pinning on inactive tokens + feathered pixel BG lock + shared noise eps!
"""
from __future__ import annotations

import argparse
import gc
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
from transformers import AutoTokenizer, Qwen3ForCausalLM


class BidirectionalRefKVCache:
    """Stores post-RoPE reference K/V from Step 0 (exact bidirectional Flux2Klein attention)."""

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


def load_davis_frames(clip_dir: Path, num_frames: int = 10, stride: int = 2, size: int = 384) -> list[Image.Image]:
    files = sorted(clip_dir.glob("*.jpg"))
    frames = []
    for i in range(num_frames):
        idx = min(i * stride, len(files) - 1)
        im = Image.open(files[idx]).convert("RGB")
        w, h = im.size
        side = min(w, h)
        left = max(0, (w - side) // 2 - 40)
        im = im.crop((left, 0, left + side, side)).resize((size, size), Image.LANCZOS)
        frames.append(im)
    return frames


@torch.no_grad()
def encode_prompts_and_free_llm(model_dir: Path, prompts: dict[str, str], device: torch.device, dtype: torch.dtype):
    print("[1/3] Encoding prompts with Qwen3-4B (then freeing LLM from RAM)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    lm = Qwen3ForCausalLM.from_pretrained(model_dir / "text_encoder", torch_dtype=dtype).to(device).eval()
    out = {}
    for key, text in prompts.items():
        messages = [{"role": "user", "content": text}]
        formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(formatted, return_tensors="pt", padding="max_length", truncation=True, max_length=256).to(device)
        hs = lm(input_ids=inp.input_ids, attention_mask=inp.attention_mask, output_hidden_states=True).hidden_states
        stacked = torch.stack([hs[9], hs[18], hs[27]], dim=1)
        B, C, L, D = stacked.shape
        emb = stacked.permute(0, 2, 1, 3).reshape(B, L, C * D).to(dtype).cpu()
        txt_ids = Flux2KleinPipeline._prepare_text_ids(emb).cpu()
        out[key] = (emb, txt_ids)
    del lm, tok
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return out


def encode_image_to_flux2_latents(vae: AutoencoderKLFlux2, im: Image.Image, device: torch.device, dtype: torch.dtype):
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=vae.dtype)
    z = vae.encode(x).latent_dist.mode()
    z_p = Flux2KleinPipeline._patchify_latents(z)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, z_p.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(device, z_p.dtype)
    z_norm = (z_p - bn_mean) / bn_std
    H_l, W_l = z_norm.shape[2], z_norm.shape[3]
    return Flux2KleinPipeline._pack_latents(z_norm).to(dtype), (H_l, W_l)


def decode_flux2_latents_to_pil(vae: AutoencoderKLFlux2, z_seq: torch.Tensor, H_l: int, W_l: int) -> Image.Image:
    B, N, C = z_seq.shape
    z_norm = z_seq.transpose(1, 2).reshape(B, C, H_l, W_l).to(vae.dtype)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(z_norm.device, z_norm.dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z_norm.device, z_norm.dtype)
    z_p = z_norm * bn_std + bn_mean
    z = Flux2KleinPipeline._unpatchify_latents(z_p)
    img = vae.decode(z, return_dict=False)[0]
    arr = ((img[0].float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_img_ids(H_l: int, W_l: int, t_coord: int, device: torch.device) -> torch.Tensor:
    return torch.cartesian_prod(
        torch.tensor([t_coord], device=device),
        torch.arange(H_l, device=device),
        torch.arange(W_l, device=device),
        torch.tensor([0], device=device),
    ).unsqueeze(0)


def build_sparse_mask_from_delta(z_hat_0: torch.Tensor, z_src: torch.Tensor, H_l: int, W_l: int, top_frac: float = 0.22, dilate_k: int = 3):
    diff = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt()
    diff_2d = diff.reshape(1, 1, H_l, W_l)
    q_thr = torch.quantile(diff_2d.flatten(), 1.0 - top_frac)
    s_thr = diff_2d.mean() + 0.90 * diff_2d.std()
    thr = torch.maximum(q_thr, s_thr)
    mask_2d = (diff_2d >= thr).float()
    if dilate_k > 1:
        mask_2d = F.max_pool2d(mask_2d, kernel_size=dilate_k, stride=1, padding=dilate_k // 2)
    mask_flat = mask_2d.reshape(-1) > 0.5
    if float(mask_flat.float().mean()) < 0.08:
        k = max(1, int(0.15 * mask_flat.numel()))
        idx = torch.topk(diff.reshape(-1), k).indices
        mask_flat = torch.zeros_like(mask_flat)
        mask_flat[idx] = True
        mask_2d = mask_flat.float().reshape(1, 1, H_l, W_l)
    return mask_flat, mask_2d


def feather_composite(pred_im: Image.Image, orig_im: Image.Image, mask_2d: torch.Tensor) -> Image.Image:
    m_np = (mask_2d[0, 0].cpu().numpy() * 255).astype(np.uint8)
    m_pil = Image.fromarray(m_np).resize(orig_im.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=4))
    alpha = np.asarray(m_pil, dtype=np.float32)[..., None] / 255.0
    p = np.asarray(pred_im, dtype=np.float32)
    o = np.asarray(orig_im, dtype=np.float32)
    return Image.fromarray(np.clip(alpha * p + (1.0 - alpha) * o, 0, 255).astype(np.uint8))


@torch.no_grad()
def run_flux2_frame(
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    kv_cache: BidirectionalRefKVCache,
    scheduler_cfg: dict,
    src_im: Image.Image,
    prompt_embeds: torch.Tensor,
    txt_ids: torch.Tensor,
    eps_shared: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    num_steps: int = 4,
    sparse_mode: bool = False,
    use_ref_kv_cache: bool = False,
    anchor_latents: torch.Tensor | None = None,
    anchor_ids: torch.Tensor | None = None,
    prev_mask_2d: torch.Tensor | None = None,
    temporal_sparse_step0: bool = False,
    top_frac: float = 0.22,
):
    t_start = time.perf_counter()
    z_src, (H_l, W_l) = encode_image_to_flux2_latents(vae, src_im, device, dtype)
    N = H_l * W_l
    lat_ids = make_img_ids(H_l, W_l, 0, device)
    src_ids = make_img_ids(H_l, W_l, 10, device)

    if anchor_latents is not None and anchor_ids is not None:
        ref_lats = torch.cat([z_src, anchor_latents], dim=1)
        ref_ids = torch.cat([src_ids, anchor_ids], dim=1)
    else:
        ref_lats = z_src
        ref_ids = src_ids

    sched = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = compute_empirical_mu(image_seq_len=N, num_steps=num_steps)
    timesteps, _ = retrieve_timesteps(sched, num_steps, device, sigmas=sigmas, mu=mu)
    sched_sigmas = sched.sigmas.to(device)

    latents = eps_shared.clone().to(device=device, dtype=dtype)
    kv_cache.clear()

    if device.type == "mps":
        torch.mps.synchronize()
    t_dit_start = time.perf_counter()

    # Step 0
    t0 = timesteps[0].expand(1).to(dtype)
    sigma0 = float(sched_sigmas[0].item())
    sigma1 = float(sched_sigmas[1].item())
    kv_cache.mode = "extract" if use_ref_kv_cache else "off"
    kv_cache.num_ref_tokens = ref_lats.shape[1]

    if sparse_mode and temporal_sparse_step0 and prev_mask_2d is not None:
        # TEMPORAL SPARSE STEP 0: dilate M_{t-1} by k=5 (~28% tokens) so EVEN Step 0 skips ~72% of target tokens!
        m_pred_2d = F.max_pool2d(prev_mask_2d, kernel_size=5, stride=1, padding=2)
        m_pred_flat = m_pred_2d.reshape(-1) > 0.5
        lat_p0 = latents[:, m_pred_flat, :]
        ids_p0 = lat_ids[:, m_pred_flat, :]
        n_p0 = lat_p0.shape[1]
        v0_p = transformer(
            hidden_states=torch.cat([lat_p0, ref_lats], dim=1),
            timestep=t0 / 1000.0,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=txt_ids,
            img_ids=torch.cat([ids_p0, ref_ids], dim=1),
            return_dict=False,
        )[0][:, :n_p0, :]
        z_hat_0 = z_src.clone()
        z_hat_0[:, m_pred_flat, :] = lat_p0 - sigma0 * v0_p
        latents[:, m_pred_flat, :] = lat_p0 + (sigma1 - sigma0) * v0_p
        # Refine tight active mask inside m_pred_flat
        diff_sub = (z_hat_0[:, m_pred_flat, :].float() - z_src[:, m_pred_flat, :].float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
        thr_sub = torch.quantile(diff_sub, 0.35)
        tight_2d = torch.zeros((1, 1, H_l, W_l), device=device)
        tight_flat = torch.zeros((N,), dtype=torch.bool, device=device)
        sub_idx = torch.nonzero(m_pred_flat, as_tuple=False).squeeze(-1)
        keep_sub = sub_idx[diff_sub >= thr_sub]
        tight_flat[keep_sub] = True
        tight_2d = F.max_pool2d(tight_flat.float().reshape(1, 1, H_l, W_l), kernel_size=3, stride=1, padding=1)
        mask_2d = tight_2d
        mask_flat = mask_2d.reshape(-1) > 0.5
        step0_frac = float(m_pred_flat.float().mean())
        active_frac = float(mask_flat.float().mean())
        z_src_s1 = (1.0 - sigma1) * z_src + sigma1 * eps_shared.to(device=device, dtype=dtype)
        latents[:, ~mask_flat, :] = z_src_s1[:, ~mask_flat, :]
    else:
        v0 = transformer(
            hidden_states=torch.cat([latents, ref_lats], dim=1),
            timestep=t0 / 1000.0,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=txt_ids,
            img_ids=torch.cat([lat_ids, ref_ids], dim=1),
            return_dict=False,
        )[0][:, :N, :]
        z_hat_0 = latents - sigma0 * v0
        latents = latents + (sigma1 - sigma0) * v0
        mask_flat, mask_2d = None, None
        step0_frac = 1.0
        active_frac = 1.0
        if sparse_mode:
            mask_flat, mask_2d = build_sparse_mask_from_delta(z_hat_0, z_src, H_l, W_l, top_frac=top_frac, dilate_k=3)
            active_frac = float(mask_flat.float().mean())
            z_src_s1 = (1.0 - sigma1) * z_src + sigma1 * eps_shared.to(device=device, dtype=dtype)
            latents[:, ~mask_flat, :] = z_src_s1[:, ~mask_flat, :]

    # Steps 1..num_steps-1
    for i in range(1, num_steps):
        ti = timesteps[i].expand(1).to(dtype)
        sig_cur = float(sched_sigmas[i].item())
        sig_nxt = float(sched_sigmas[i + 1].item())

        if sparse_mode and mask_flat is not None:
            lat_act = latents[:, mask_flat, :]
            ids_act = lat_ids[:, mask_flat, :]
            n_act = lat_act.shape[1]
            if use_ref_kv_cache:
                kv_cache.mode = "cached"
                v_act = transformer(
                    hidden_states=lat_act,
                    timestep=ti / 1000.0,
                    guidance=None,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=txt_ids,
                    img_ids=ids_act,
                    return_dict=False,
                )[0]
            else:
                kv_cache.mode = "off"
                v_act = transformer(
                    hidden_states=torch.cat([lat_act, ref_lats], dim=1),
                    timestep=ti / 1000.0,
                    guidance=None,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=txt_ids,
                    img_ids=torch.cat([ids_act, ref_ids], dim=1),
                    return_dict=False,
                )[0][:, :n_act, :]
            latents[:, mask_flat, :] = lat_act + (sig_nxt - sig_cur) * v_act
            z_src_sn = (1.0 - sig_nxt) * z_src + sig_nxt * eps_shared.to(device=device, dtype=dtype)
            latents[:, ~mask_flat, :] = z_src_sn[:, ~mask_flat, :]
        else:
            kv_cache.mode = "off"
            vi = transformer(
                hidden_states=torch.cat([latents, ref_lats], dim=1),
                timestep=ti / 1000.0,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=txt_ids,
                img_ids=torch.cat([lat_ids, ref_ids], dim=1),
                return_dict=False,
            )[0][:, :N, :]
            latents = latents + (sig_nxt - sig_cur) * vi

    kv_cache.clear()
    if device.type == "mps":
        torch.mps.synchronize()
    dit_sec = time.perf_counter() - t_dit_start

    pred_im = decode_flux2_latents_to_pil(vae, latents, H_l, W_l)
    if sparse_mode and mask_2d is not None:
        pred_im = feather_composite(pred_im, src_im, mask_2d)
    total_sec = time.perf_counter() - t_start
    return pred_im, latents.detach(), mask_2d, {
        "dit_s": dit_sec, "total_s": total_sec, "step0_frac": step0_frac, "active_frac": active_frac
    }


def compute_video_metrics(origs: list[Image.Image], preds: list[Image.Image]) -> dict:
    temp_errs, bg_psnrs, edit_deltas, fg_color_stds = [], [], [], []
    fg_rgb_means = []
    for t in range(len(preds)):
        o = np.asarray(origs[t], dtype=np.float32) / 255.0
        p = np.asarray(preds[t], dtype=np.float32) / 255.0
        diff = np.abs(p - o).mean(axis=-1)
        edit_deltas.append(float(diff.mean()))
        # Unedited BG: pixels changed by < 0.03 in at least bottom 65%
        thr_bg = np.quantile(diff, 0.65)
        bg_m = diff <= max(thr_bg, 0.02)
        mse_bg = float(((p[bg_m] - o[bg_m]) ** 2).mean()) if bg_m.sum() > 100 else 1e-8
        bg_psnrs.append(10.0 * math.log10(1.0 / max(mse_bg, 1e-8)))
        # Edited FG appearance consistency: mean RGB of top-8% edited pixels (the dress!)
        fg_m = diff >= np.quantile(diff, 0.92)
        fg_rgb_means.append(p[fg_m].mean(axis=0))
        if t > 0:
            o_prev = np.asarray(origs[t - 1], dtype=np.float32) / 255.0
            p_prev = np.asarray(preds[t - 1], dtype=np.float32) / 255.0
            temp_errs.append(float(np.abs((p - p_prev) - (o - o_prev)).mean()))
    fg_rgb_arr = np.stack(fg_rgb_means, axis=0)
    fg_drift = float(np.std(fg_rgb_arr, axis=0).mean())
    return {
        "temporal_flicker_l1": round(float(np.mean(temp_errs)), 4) if temp_errs else 0.0,
        "bg_lock_psnr_db": round(float(np.mean(bg_psnrs)), 2),
        "fg_color_drift_std": round(fg_drift, 4),
        "mean_edit_delta": round(float(np.mean(edit_deltas)), 4),
    }


def save_comparison_gif(frames_rows: list[tuple[str, list[Image.Image]]], out_gif: Path, duration_ms: int = 240):
    n = len(frames_rows[0][1])
    S = 288
    pad = 26
    gif_frames = []
    for t in range(n):
        canvas = Image.new("RGB", (S * len(frames_rows), S + pad), (12, 16, 26))
        draw = ImageDraw.Draw(canvas)
        for ci, (lbl, seq) in enumerate(frames_rows):
            canvas.paste(seq[t].resize((S, S), Image.LANCZOS), (ci * S, pad))
            draw.text((ci * S + 8, 6), f"{lbl} [f{t:02d}]", fill=(134, 239, 172) if ci == len(frames_rows) - 1 else (235, 243, 255))
        gif_frames.append(canvas)
    # Ping-pong loop so motion is smooth & easy to inspect!
    loop_seq = gif_frames + gif_frames[-2:0:-1]
    loop_seq[0].save(out_gif, save_all=True, append_images=loop_seq[1:], duration=duration_ms, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--clip", type=str, default="lucia")
    args = ap.parse_args()

    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
    OUT_DIR = ROOT / "results" / "flux2_temporal_sparse_anchor"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16

    frames = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p" / args.clip, num_frames=args.num_frames, stride=args.stride, size=args.size)
    print(f"[Setup] Loaded {len(frames)} frames of DAVIS '{args.clip}' @ {args.size}x{args.size} on {device} ({dtype})", flush=True)

    p_single = "Change her black dress into a bright crimson red floral summer dress with white flowers, keeping her pose, yellow backpack, face, and park background unchanged."
    p_anchor = "Edit the first image so her dress matches the exact bright crimson red floral summer dress with white flowers from the second image, keeping her exact pose, yellow backpack, face, and park background from the first image unchanged."

    cache_p = OUT_DIR / f"prompt_cache_{args.clip}.pt"
    if cache_p.exists():
        print(f"[1/3] Loading cached Qwen3-4B prompt embeddings from {cache_p} (0s!)...", flush=True)
        encoded = torch.load(cache_p, map_location="cpu", weights_only=False)
    else:
        encoded = encode_prompts_and_free_llm(MODEL_DIR, {"single": p_single, "anchor": p_anchor}, device, dtype)
        torch.save(encoded, cache_p)
    emb_single, tid_single = encoded["single"][0].to(device), encoded["single"][1].to(device)
    emb_anchor, tid_anchor = encoded["anchor"][0].to(device), encoded["anchor"][1].to(device)

    print("[2/3] Loading FLUX.2-klein-4B Transformer + Bidirectional Ref-KV Processors + VAE...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype).to(device).eval()
    transformer = Flux2Transformer2DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype).to(device).eval()
    kv_cache = BidirectionalRefKVCache()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(SparseDoubleRefKVProcessor(i, kv_cache))
    for i, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(SparseSingleRefKVProcessor(i, kv_cache))
    scheduler_cfg = json.loads((MODEL_DIR / "scheduler/scheduler_config.json").read_text()) if (MODEL_DIR / "scheduler/scheduler_config.json").exists() else {
        "_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000
    }

    H_l, W_l = args.size // 16, args.size // 16
    gen = torch.Generator("cpu").manual_seed(42)
    eps_shared = torch.randn((1, H_l * W_l, 128), generator=gen, dtype=torch.float32).to(device, dtype)

    # ===== METHOD 1: Official Dense FLUX.2-klein-4B =====
    print(f"\n[Method 1/3] Official Dense FLUX.2-klein-4B ({args.num_frames} frames, 100% tokens)...", flush=True)
    dense_imgs, dense_times = [], []
    for t, im in enumerate(frames):
        pred, _, _, st = run_flux2_frame(transformer, vae, kv_cache, scheduler_cfg, im, emb_single, tid_single, eps_shared, device, dtype, num_steps=args.steps, sparse_mode=False, use_ref_kv_cache=False)
        dense_imgs.append(pred)
        dense_times.append(st["dit_s"])
        print(f"  [Dense f{t:02d}] DiT={st['dit_s']:.2f}s", flush=True)

    # ===== METHOD 2: Independent SparseEdit FLUX.2 (No Anchor, Dense Step 0) =====
    print(f"\n[Method 2/3] SparseEdit FLUX.2 (Ref KV Cache + Sparse Steps 1-3, No Anchor, {args.num_frames} frames)...", flush=True)
    sparse_imgs, sparse_times, sparse_fracs = [], [], []
    m0_anchor = None
    for t, im in enumerate(frames):
        pred, _, m2d, st = run_flux2_frame(transformer, vae, kv_cache, scheduler_cfg, im, emb_single, tid_single, eps_shared, device, dtype, num_steps=args.steps, sparse_mode=True, use_ref_kv_cache=True, top_frac=0.22)
        sparse_imgs.append(pred)
        sparse_times.append(st["dit_s"])
        sparse_fracs.append(st["active_frac"])
        if t == 0:
            m0_anchor = m2d.clone()
        print(f"  [Sparse f{t:02d}] DiT={st['dit_s']:.2f}s | active={st['active_frac']*100:.1f}%", flush=True)

    # ===== METHOD 3 (OURS): Temporal SparseEdit (Sparse Step 0 + Sparse Steps 1-3) + Masked Foreground Anchor KV (E_0[M_0]) =====
    print(f"\n[Method 3/3] OURS: Temporal SparseEdit + Masked Foreground Anchor KV (E_0[M_0], {args.num_frames} frames)...", flush=True)
    anc_im = sparse_imgs[0]
    anc_lat_full, _ = encode_image_to_flux2_latents(vae, anc_im, device, dtype)
    anc_ids_full = make_img_ids(H_l, W_l, 20, device)
    # MASKED FOREGROUND ANCHOR: inject ONLY the ~15% edited foreground tokens of E_0 (ZERO background pan conflict + <1% overhead!)
    m0_flat = m0_anchor.reshape(-1) > 0.5
    anc_lat_fg = anc_lat_full[:, m0_flat, :]
    anc_ids_fg = anc_ids_full[:, m0_flat, :]
    print(f"  [Anchor E_0] Compressed from {anc_lat_full.shape[1]} -> {anc_lat_fg.shape[1]} foreground tokens ({m0_flat.float().mean()*100:.1f}%)!", flush=True)

    ours_imgs, ours_times, ours_fracs, ours_s0_fracs = [anc_im], [sparse_times[0]], [sparse_fracs[0]], [1.0]
    prev_m = m0_anchor.clone()
    for t in range(1, len(frames)):
        pred, _, m2d, st = run_flux2_frame(
            transformer, vae, kv_cache, scheduler_cfg, frames[t], emb_anchor, tid_anchor, eps_shared, device, dtype,
            num_steps=args.steps, sparse_mode=True, use_ref_kv_cache=True,
            anchor_latents=anc_lat_fg, anchor_ids=anc_ids_fg,
            prev_mask_2d=prev_m, temporal_sparse_step0=True, top_frac=0.22,
        )
        ours_imgs.append(pred)
        ours_times.append(st["dit_s"])
        ours_fracs.append(st["active_frac"])
        ours_s0_fracs.append(st["step0_frac"])
        prev_m = m2d.clone()
        print(f"  [Ours-Temporal+FGAnchor f{t:02d}] DiT={st['dit_s']:.2f}s | s0={st['step0_frac']*100:.1f}% | s1-3={st['active_frac']*100:.1f}%", flush=True)

    m_dense = compute_video_metrics(frames, dense_imgs)
    m_dense["mean_dit_s"] = round(float(np.mean(dense_times[1:])), 2)
    m_dense["speedup_vs_dense"] = 1.0
    m_dense["mean_active_pct"] = 100.0

    m_sparse = compute_video_metrics(frames, sparse_imgs)
    m_sparse["mean_dit_s"] = round(float(np.mean(sparse_times[1:])), 2)
    m_sparse["speedup_vs_dense"] = round(m_dense["mean_dit_s"] / max(m_sparse["mean_dit_s"], 1e-4), 2)
    m_sparse["mean_active_pct"] = round(float(np.mean(sparse_fracs[1:]) * 100), 1)

    m_ours = compute_video_metrics(frames, ours_imgs)
    m_ours["mean_dit_s"] = round(float(np.mean(ours_times[1:])), 2)
    m_ours["speedup_vs_dense"] = round(m_dense["mean_dit_s"] / max(m_ours["mean_dit_s"], 1e-4), 2)
    m_ours["mean_step0_pct"] = round(float(np.mean(ours_s0_fracs[1:]) * 100), 1)
    m_ours["mean_active_pct"] = round(float(np.mean(ours_fracs[1:]) * 100), 1)
    m_ours["anchor_fg_tokens"] = int(anc_lat_fg.shape[1])

    summary = {"clip": args.clip, "num_frames": args.num_frames, "size": args.size, "steps": args.steps, "dense": m_dense, "sparse_no_anchor": m_sparse, "ours_temporal_sparse_fg_anchor_kv": m_ours}
    print("\n=== FINAL 10-FRAME 3-WAY VIDEO BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    (OUT_DIR / f"metrics_{args.clip}_{args.num_frames}f.json").write_text(json.dumps(summary, indent=2))

    # Save 10-frame high-res filmstrip (2 panels of 5 frames OR 10-col crisp strip)
    S = 192
    pad = 26
    rows = [
        (f"1. Original DAVIS '{args.clip}' ({args.num_frames} frames, stride={args.stride})", frames),
        (f"2. Dense FLUX.2-klein-4B | Flicker={m_dense['temporal_flicker_l1']} | BG={m_dense['bg_lock_psnr_db']}dB | DiT={m_dense['mean_dit_s']}s (1.0x, 100% tok)", dense_imgs),
        (f"3. SparseEdit FLUX.2 (No Anchor) | Flicker={m_sparse['temporal_flicker_l1']} | BG={m_sparse['bg_lock_psnr_db']}dB | DiT={m_sparse['mean_dit_s']}s ({m_sparse['speedup_vs_dense']}x, {m_sparse['mean_active_pct']}% tok)", sparse_imgs),
        (f"4. OURS: Temporal SparseEdit + FG Anchor KV ({m_ours['anchor_fg_tokens']} tok) | Flicker={m_ours['temporal_flicker_l1']} | BG={m_ours['bg_lock_psnr_db']}dB | DiT={m_ours['mean_dit_s']}s ({m_ours['speedup_vs_dense']}x, s0={m_ours['mean_step0_pct']}%, s1-3={m_ours['mean_active_pct']}%)", ours_imgs),
    ]
    sheet = Image.new("RGB", (S * args.num_frames, (S + pad) * len(rows)), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (hdr, imgs) in enumerate(rows):
        y0 = ri * (S + pad)
        draw.text((8, y0 + 6), hdr, fill=(134, 239, 172) if ri == 3 else (235, 243, 255))
        for ci, im in enumerate(imgs):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + pad))
            draw.rectangle([ci * S, y0 + pad, ci * S + 34, y0 + pad + 15], fill=(0, 0, 0))
            draw.text((ci * S + 3, y0 + pad + 2), f"f{ci}", fill=(250, 204, 21))

    out_jpg = OUT_DIR / f"flux2_video_compare_{args.clip}_{args.num_frames}f.jpg"
    sheet.save(out_jpg, quality=94)
    art_jpg = Path(f"/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/flux2_video_compare_{args.clip}_{args.num_frames}f.jpg")
    sheet.save(art_jpg, quality=94)

    # Also save animated side-by-side comparison GIF!
    out_gif = OUT_DIR / f"flux2_video_compare_{args.clip}_{args.num_frames}f.gif"
    art_gif = Path(f"/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b/flux2_video_compare_{args.clip}_{args.num_frames}f.gif")
    save_comparison_gif([
        ("Original", frames),
        (f"Dense ({m_dense['mean_dit_s']}s)", dense_imgs),
        (f"Sparse ({m_sparse['mean_dit_s']}s)", sparse_imgs),
        (f"OURS+FG-Anchor ({m_ours['mean_dit_s']}s)", ours_imgs),
    ], out_gif)
    save_comparison_gif([
        ("Original", frames),
        (f"Dense ({m_dense['mean_dit_s']}s)", dense_imgs),
        (f"Sparse ({m_sparse['mean_dit_s']}s)", sparse_imgs),
        (f"OURS+FG-Anchor ({m_ours['mean_dit_s']}s)", ours_imgs),
    ], art_gif)
    print(f"Saved filmstrip -> {out_jpg}\nSaved animated GIF -> {out_gif}", flush=True)


if __name__ == "__main__":
    main()
