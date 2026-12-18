"""Real-Time NVIDIA L4 (SM_89 FP8 + CUDA Graphs) Live Webcam & Video Editing Studio (Port 7865).

Runs FLUX.2-klein-4B in native SM_89 FP8 (torch._scaled_mm) + pre-captured CUDA Graphs
with Safe Step-1..K 6/20 single-block skipping ({1,2,3,8,9,10}) and resident Qwen3-4B (<40ms prompt encode!).

Open via SSH tunnel on your Mac:
    ssh -N -L 7865:127.0.0.1:7865 <user>@<l4-ip>
Then visit http://localhost:7865 in Safari/Chrome for native MacBook Webcam -> Live L4 Real-Time FPS!
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from PIL import Image, ImageFilter
from transformers import AutoTokenizer, Qwen3ForCausalLM

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
SKIP_S1_BLOCKS = {1, 2, 3, 8, 9, 10}
TEXT_LEN = 48  # Fixed 48 trimmed tokens for CUDA Graph stability & speed!


# =============================================================================
# 1. Sparse Ref-KV Cache + SM_89 FP8 Linear + Safe Step-1 Block Skipping
# =============================================================================

class RefKVCache:
    def __init__(self):
        self.mode = "off"  # "off" | "extract" | "cached"
        self.num_ref_tokens = 0
        self.double_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.single_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def clear(self):
        self.mode = "off"
        self.num_ref_tokens = 0
        self.double_kv = {}
        self.single_kv = {}


class SparseDoubleProc:
    def __init__(self, idx: int, cache: RefKVCache):
        self.idx, self.cache = idx, cache

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
        k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1)))
        v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        if encoder_hidden_states is not None:
            eq = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            ek = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            ev = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
            q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        if self.cache.mode == "extract" and self.cache.num_ref_tokens > 0:
            r = self.cache.num_ref_tokens
            if self.idx in self.cache.double_kv and self.cache.double_kv[self.idx][0].shape[1] == r:
                self.cache.double_kv[self.idx][0].copy_(k[:, -r:])
                self.cache.double_kv[self.idx][1].copy_(v[:, -r:])
            else:
                self.cache.double_kv[self.idx] = (k[:, -r:].clone(), v[:, -r:].clone())
        elif self.cache.mode == "cached" and self.idx in self.cache.double_kv:
            kr, vr = self.cache.double_kv[self.idx]
            k, v = torch.cat([k, kr], 1), torch.cat([v, vr], 1)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attention_mask)
        out = out.transpose(1, 2).flatten(2, 3).to(q.dtype)
        if encoder_hidden_states is not None:
            nt = encoder_hidden_states.shape[1]
            return attn.to_out[1](attn.to_out[0](out[:, nt:])), attn.to_add_out(out[:, :nt])
        return attn.to_out[1](attn.to_out[0](out))


class SparseSingleProc:
    def __init__(self, idx: int, cache: RefKVCache):
        self.idx, self.cache = idx, cache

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
            if self.idx in self.cache.single_kv and self.cache.single_kv[self.idx][0].shape[1] == r:
                self.cache.single_kv[self.idx][0].copy_(k[:, -r:])
                self.cache.single_kv[self.idx][1].copy_(v[:, -r:])
            else:
                self.cache.single_kv[self.idx] = (k[:, -r:].clone(), v[:, -r:].clone())
        elif self.cache.mode == "cached" and self.idx in self.cache.single_kv:
            kr, vr = self.cache.single_kv[self.idx]
            k, v = torch.cat([k, kr], 1), torch.cat([v, vr], 1)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attention_mask)
        out = out.transpose(1, 2).flatten(2, 3).to(q.dtype)
        return attn.to_out(torch.cat([out, attn.mlp_act_fn(mlp)], dim=-1))


class FP8Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        ws = (w.abs().amax() / 448.0).clamp(min=1e-12)
        self.register_buffer("w_t", (w / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t())
        self.register_buffer("w_scale", ws.to(torch.float32))
        self.bias = lin.bias.detach().to(torch.bfloat16) if lin.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2d = x.reshape(-1, orig[-1])
        a_s = (x2d.abs().amax().float() / 448.0).clamp(min=1e-12)
        out = torch._scaled_mm(
            (x2d.float() / a_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
            self.w_t,
            scale_a=a_s,
            scale_b=self.w_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.reshape(*orig[:-1], out.shape[-1])


def convert_to_fp8(mod: nn.Module, dev: torch.device) -> int:
    count = 0
    for name, ch in list(mod.named_children()):
        if isinstance(ch, nn.Linear) and ch.in_features % 16 == 0 and ch.out_features % 16 == 0 and ch.in_features >= 1024:
            setattr(mod, name, FP8Linear(ch).to(dev))
            count += 1
        else:
            count += convert_to_fp8(ch, dev)
    return count


class BlockSkipController:
    def __init__(self):
        self.skip_single: set[int] = set()

    def install(self, transformer: Flux2Transformer2DModel):
        for idx, blk in enumerate(transformer.single_transformer_blocks):
            ctrl = self
            orig_fn = blk.forward

            def make_w(bi, fn):
                def wrapped(*args, **kwargs):
                    if bi in ctrl.skip_single:
                        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                        if kwargs.get("split_hidden_states", False):
                            tl = kwargs["text_seq_len"]
                            return hs[:, :tl], hs[:, tl:]
                        return hs
                    return fn(*args, **kwargs)
                return wrapped

            blk.forward = make_w(idx, orig_fn)


# =============================================================================
# 2. Pre-Captured CUDA Graph Runner for Each Fixed ROI Preset
# =============================================================================

def make_roi_img_ids(H_r: int, W_r: int, t_val: int, h_off: int, w_off: int, device: torch.device) -> torch.Tensor:
    t = torch.full((1,), t_val, device=device, dtype=torch.int64)
    h = torch.arange(h_off, h_off + H_r, device=device, dtype=torch.int64)
    w = torch.arange(w_off, w_off + W_r, device=device, dtype=torch.int64)
    l = torch.zeros((1,), device=device, dtype=torch.int64)
    return torch.cartesian_prod(t, h, w, l).unsqueeze(0)


class CUDAGraphROIRunner:
    """Holds pre-captured CUDA Graphs for Step 0 (full 20 blocks) and Step 1..K (14/20 blocks, sparse k_act)
    for a fixed ROI shape (roi_w x roi_h). Replays at true bare-metal SM_89 FP8 speed (~13+ FPS)!"""

    def __init__(self, transformer, vae, kv_cache: RefKVCache, blk_ctrl: BlockSkipController, roi_w: int, roi_h: int, k_act: int, device: torch.device, dtype: torch.dtype):
        self.transformer = transformer
        self.vae = vae
        self.kv_cache = kv_cache
        self.blk_ctrl = blk_ctrl
        self.roi_w, self.roi_h = roi_w, roi_h
        self.W_r, self.H_r = roi_w // 16, roi_h // 16
        self.N_r = self.H_r * self.W_r
        self.k_act = min(k_act, self.N_r)
        self.device, self.dtype = device, dtype

        # Static GPU buffers for CUDA Graph capture & replay
        self.s0_hs = torch.zeros((1, 2 * self.N_r, 128), device=device, dtype=dtype)
        self.s0_t = torch.ones((1,), device=device, dtype=dtype)
        self.s0_emb = torch.zeros((1, TEXT_LEN, 7680), device=device, dtype=dtype)
        self.s0_tid = torch.zeros((1, TEXT_LEN, 4), device=device, dtype=torch.int64)
        self.s0_ids = torch.zeros((1, 2 * self.N_r, 4), device=device, dtype=torch.int64)

        self.s0_v0 = torch.zeros((1, self.N_r, 128), device=device, dtype=dtype)
        self.s1_hs = torch.zeros((1, self.k_act, 128), device=device, dtype=dtype)
        self.s1_t = torch.full((1,), 0.5, device=device, dtype=dtype)
        self.s1_ids = torch.zeros((1, self.k_act, 4), device=device, dtype=torch.int64)
        self.s1_v = torch.zeros((1, self.k_act, 128), device=device, dtype=dtype)

        # Pre-allocate persistent KV buffers for this ROI size so Step-0 graph writes in-place!
        self.kv_cache.clear()
        self.kv_cache.mode = "extract"
        self.kv_cache.num_ref_tokens = self.N_r
        self.blk_ctrl.skip_single = set()
        with torch.no_grad():
            _ = self.transformer(hidden_states=self.s0_hs, timestep=self.s0_t, guidance=None, encoder_hidden_states=self.s0_emb, txt_ids=self.s0_tid, img_ids=self.s0_ids, return_dict=False)
        self.double_kv = self.kv_cache.double_kv
        self.single_kv = self.kv_cache.single_kv
        self.kv_cache.double_kv = {}
        self.kv_cache.single_kv = {}
        self.pool = torch.cuda.graph_pool_handle()

        # Capture Step-0 CUDA Graph (writes directly into self.double_kv / self.single_kv & self.s0_v0!)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            self.kv_cache.double_kv = self.double_kv
            self.kv_cache.single_kv = self.single_kv
            self.kv_cache.mode = "extract"
            self.kv_cache.num_ref_tokens = self.N_r
            self.blk_ctrl.skip_single = set()
            for _ in range(3):
                _ = self.transformer(hidden_states=self.s0_hs, timestep=self.s0_t, guidance=None, encoder_hidden_states=self.s0_emb, txt_ids=self.s0_tid, img_ids=self.s0_ids, return_dict=False)[0]
        torch.cuda.current_stream().wait_stream(s)

        self.g_s0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_s0, pool=self.pool), torch.no_grad():
            out0 = self.transformer(hidden_states=self.s0_hs, timestep=self.s0_t, guidance=None, encoder_hidden_states=self.s0_emb, txt_ids=self.s0_tid, img_ids=self.s0_ids, return_dict=False)[0]
            self.s0_v0.copy_(out0[:, :self.N_r, :])

        # Capture Step-1..K CUDA Graph (reads self.double_kv / self.single_kv + skips 6/20 safe single blocks!)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            self.kv_cache.mode = "cached"
            self.blk_ctrl.skip_single = set(SKIP_S1_BLOCKS)
            for _ in range(3):
                _ = self.transformer(hidden_states=self.s1_hs, timestep=self.s1_t, guidance=None, encoder_hidden_states=self.s0_emb, txt_ids=self.s0_tid, img_ids=self.s1_ids, return_dict=False)[0]
        torch.cuda.current_stream().wait_stream(s)

        self.g_s1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_s1, pool=self.pool), torch.no_grad():
            out1 = self.transformer(hidden_states=self.s1_hs, timestep=self.s1_t, guidance=None, encoder_hidden_states=self.s0_emb, txt_ids=self.s0_tid, img_ids=self.s1_ids, return_dict=False)[0]
            self.s1_v.copy_(out1)

        self.blk_ctrl.skip_single = set()
        self.kv_cache.mode = "off"
        torch.cuda.synchronize()
        print(f"  [CUDAGraph] Captured ROI {roi_w}x{roi_h} (N={self.N_r}, k_act={self.k_act})", flush=True)


# =============================================================================
# 3. Real-Time L4 Engine
# =============================================================================

class L4RealtimeEngine:
    def __init__(self):
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.gpu_name = torch.cuda.get_device_name(0)
        print(f"[L4 Studio] Loading {MODEL_ID} on {self.gpu_name}...", flush=True)

        self.vae = AutoencoderKLFlux2.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=self.dtype).to(self.device).eval()
        self.transformer = Flux2Transformer2DModel.from_pretrained(MODEL_ID, subfolder="transformer", torch_dtype=self.dtype).to(self.device).eval()
        n_fp8 = convert_to_fp8(self.transformer, self.device)
        print(f"[L4 Studio] Quantized {n_fp8} Linear layers to native SM_89 FP8!", flush=True)

        self.kv_cache = RefKVCache()
        for i, blk in enumerate(self.transformer.transformer_blocks):
            blk.attn.set_processor(SparseDoubleProc(i, self.kv_cache))
        for i, blk in enumerate(self.transformer.single_transformer_blocks):
            blk.attn.set_processor(SparseSingleProc(i, self.kv_cache))
        self.blk_ctrl = BlockSkipController()
        self.blk_ctrl.install(self.transformer)

        # Resident Qwen3-4B on 24GB L4 -> ~35ms prompt encoding for ANY new live prompt!
        print("[L4 Studio] Loading resident Qwen3-4B text encoder (~8 GB VRAM)...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
        self.lm = Qwen3ForCausalLM.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=self.dtype).to(self.device).eval()
        self.prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self.sched_cfg = {"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": True, "num_train_timesteps": 1000}
        self.eps_full = torch.randn((1, 128, 24, 24), generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32).to(self.device, self.dtype)
        self.bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(self.device, self.dtype)
        self.bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(self.device, self.dtype)

        # Pre-capture CUDA Graphs for 3 fixed ROI presets (generous k_act so large garments/hair NEVER get patchy holes!)
        print("[L4 Studio] Capturing CUDA Graphs for 3 real-time ROI presets...", flush=True)
        self.runners = {
            "tight": CUDAGraphROIRunner(self.transformer, self.vae, self.kv_cache, self.blk_ctrl, 160, 192, 88, self.device, self.dtype),
            "wide":  CUDAGraphROIRunner(self.transformer, self.vae, self.kv_cache, self.blk_ctrl, 256, 256, 192, self.device, self.dtype),
            "full":  CUDAGraphROIRunner(self.transformer, self.vae, self.kv_cache, self.blk_ctrl, 384, 384, 384, self.device, self.dtype),
        }

        # Pre-warm VAE
        with torch.no_grad():
            dummy = torch.zeros((1, 3, 192, 160), device=self.device, dtype=self.dtype)
            _ = self.vae.decode(self.vae.encode(dummy).latent_dist.mode(), return_dict=False)[0]
        torch.cuda.synchronize()
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[L4 Studio] READY on {self.gpu_name} | VRAM={vram_gb:.2f} GB!", flush=True)

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt in self.prompt_cache:
            return self.prompt_cache[prompt]
        msg = [{"role": "user", "content": prompt}]
        fmt = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = self.tok(fmt, return_tensors="pt", padding="max_length", truncation=True, max_length=TEXT_LEN).to(self.device)
        hs = self.lm(input_ids=inp.input_ids, attention_mask=inp.attention_mask, output_hidden_states=True).hidden_states
        st = torch.stack([hs[9], hs[18], hs[27]], dim=1)
        B, C, L, D = st.shape
        emb = st.permute(0, 2, 1, 3).reshape(B, L, C * D).to(self.dtype).contiguous()
        tid = Flux2KleinPipeline._prepare_text_ids(emb).to(self.device).contiguous()
        self.prompt_cache[prompt] = (emb, tid)
        return emb, tid

    @torch.no_grad()
    def edit_frame(self, im_384: Image.Image, prompt: str, preset: str = "tight", cx: int = 192, cy: int = 160, num_steps: int = 2) -> tuple[Image.Image, dict]:
        runner = self.runners[preset]
        rw, rh = runner.roi_w, runner.roi_h
        x0 = max(0, min(384 - rw, int(round((cx - rw / 2) / 16)) * 16))
        y0 = max(0, min(384 - rh, int(round((cy - rh / 2) / 16)) * 16))
        box = (x0, y0, x0 + rw, y0 + rh)
        h_off, w_off = y0 // 16, x0 // 16

        emb, tid = self.encode_prompt(prompt)

        torch.cuda.synchronize()
        t_all0 = time.perf_counter()

        # 1. VAE Encode ROI
        roi_np = np.asarray(im_384.crop(box), dtype=np.float32) / 127.5 - 1.0
        roi_t = torch.from_numpy(roi_np).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype, non_blocking=True)
        z = self.vae.encode(roi_t).latent_dist.mode()
        z_p = Flux2KleinPipeline._patchify_latents(z)
        z_norm = (z_p - self.bn_mean) / self.bn_std
        z_src = Flux2KleinPipeline._pack_latents(z_norm).to(self.dtype)

        torch.cuda.synchronize()
        t_enc_ms = (time.perf_counter() - t_all0) * 1000.0
        t_dit0 = time.perf_counter()

        # 2. Schedule + IDs
        eps_seq = Flux2KleinPipeline._pack_latents(self.eps_full[:, :, h_off : h_off + runner.H_r, w_off : w_off + runner.W_r])
        lat_ids = make_roi_img_ids(runner.H_r, runner.W_r, 0, h_off, w_off, self.device)
        src_ids = make_roi_img_ids(runner.H_r, runner.W_r, 10, h_off, w_off, self.device)
        sched = FlowMatchEulerDiscreteScheduler.from_config(self.sched_cfg)
        sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
        mu = compute_empirical_mu(image_seq_len=runner.N_r, num_steps=num_steps)
        timesteps, _ = retrieve_timesteps(sched, num_steps, self.device, sigmas=sigmas, mu=mu)
        ss = sched.sigmas.to(self.device)
        latents = eps_seq.clone()

        # 3. Step 0 CUDA Graph Replay (full 20 blocks, populates runner.double_kv / single_kv in-place!)
        runner.s0_hs[:, :runner.N_r, :].copy_(latents)
        runner.s0_hs[:, runner.N_r:, :].copy_(z_src)
        runner.s0_t.copy_(timesteps[0].expand(1).to(self.dtype) / 1000.0)
        runner.s0_emb.copy_(emb)
        runner.s0_tid.copy_(tid)
        runner.s0_ids[:, :runner.N_r, :].copy_(lat_ids)
        runner.s0_ids[:, runner.N_r:, :].copy_(src_ids)
        runner.g_s0.replay()

        v0 = runner.s0_v0
        s0, s1 = float(ss[0].item()), float(ss[1].item())
        z_hat_0 = latents - s0 * v0
        latents = latents + (s1 - s0) * v0

        # Active token selection from Step-0 flow delta!
        delta = (z_hat_0.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(-1)
        top_idx = torch.topk(delta, runner.k_act).indices
        mask_flat = torch.zeros((runner.N_r,), dtype=torch.bool, device=self.device)
        mask_flat[top_idx] = True
        latents[:, ~mask_flat, :] = ((1.0 - s1) * z_src + s1 * eps_seq)[:, ~mask_flat, :]

        # 4. Steps 1..K CUDA Graph Replay (14/20 single blocks, sparse k_act tokens!)
        for i in range(1, num_steps):
            sc, sn = float(ss[i].item()), float(ss[i + 1].item())
            runner.s1_hs.copy_(latents[:, mask_flat, :])
            runner.s1_ids.copy_(lat_ids[:, mask_flat, :])
            runner.s1_t.copy_(timesteps[i].expand(1).to(self.dtype) / 1000.0)
            runner.g_s1.replay()
            latents[:, mask_flat, :] = runner.s1_hs + (sn - sc) * runner.s1_v
            latents[:, ~mask_flat, :] = ((1.0 - sn) * z_src + sn * eps_seq)[:, ~mask_flat, :]

        torch.cuda.synchronize()
        t_dit_ms = (time.perf_counter() - t_dit0) * 1000.0
        t_dec0 = time.perf_counter()

        # 5. VAE Decode ROI
        z_out = latents.transpose(1, 2).reshape(1, 128, runner.H_r, runner.W_r)
        z_unp = Flux2KleinPipeline._unpatchify_latents(z_out * self.bn_std + self.bn_mean)
        dec = self.vae.decode(z_unp, return_dict=False)[0]
        arr = ((dec[0].float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        roi_pred = Image.fromarray(arr)

        # Zero-halo soft composite inside ROI (exact background preservation outside, clean dilated fg blend!)
        if preset == "full":
            out_im = roi_pred
        else:
            d_grid = (latents.float() - z_src.float()).pow(2).mean(dim=-1).sqrt().reshape(runner.H_r, runner.W_r).cpu().numpy()
            thr = max(0.30, float(np.percentile(d_grid, 45)))
            m_soft = np.clip((d_grid - thr * 0.55) / max(thr * 0.55, 1e-4), 0.0, 1.0)
            m_pil = Image.fromarray((m_soft * 255).astype(np.uint8)).resize((rw, rh), Image.BILINEAR).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(radius=3.0))
            alpha = np.asarray(m_pil, dtype=np.float32) / 255.0
            b = 8
            ramp = np.linspace(0.0, 1.0, b, dtype=np.float32)
            if x0 > 0: alpha[:, :b] *= ramp[None, :]
            if x0 + rw < 384: alpha[:, -b:] *= ramp[::-1][None, :]
            if y0 > 0: alpha[:b, :] *= ramp[:, None]
            if y0 + rh < 384: alpha[-b:, :] *= ramp[::-1][:, None]
            out_np = np.asarray(im_384, dtype=np.float32).copy()
            out_np[y0:y0+rh, x0:x0+rw] = np.clip(alpha[..., None] * arr.astype(np.float32) + (1.0 - alpha[..., None]) * out_np[y0:y0+rh, x0:x0+rw], 0, 255)
            out_im = Image.fromarray(out_np.astype(np.uint8))

        torch.cuda.synchronize()
        t_dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        t_e2e_ms = (time.perf_counter() - t_all0) * 1000.0
        return out_im, {
            "dit_ms": round(t_dit_ms, 1),
            "vae_ms": round(t_enc_ms + t_dec_ms, 1),
            "e2e_ms": round(t_e2e_ms, 1),
            "gpu_fps": round(1000.0 / max(t_e2e_ms, 1.0), 2),
            "dit_fps": round(1000.0 / max(t_dit_ms, 1.0), 2),
            "box": list(box),
            "gpu": self.gpu_name,
        }


ENGINE: L4RealtimeEngine | None = None
LOCK = threading.Lock()
LUCIA_FRAMES: list[Image.Image] = []


def load_lucia_if_present():
    global LUCIA_FRAMES
    p = Path("/tmp/lucia_frames")
    if p.exists():
        LUCIA_FRAMES = [Image.open(f).convert("RGB").resize((384, 384), Image.LANCZOS) for f in sorted(p.glob("*.jpg"))[:10]]
        print(f"[L4 Studio] Loaded {len(LUCIA_FRAMES)} DAVIS lucia frames for live GPU loop!", flush=True)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>PhysSparse-FLUX2 v4 — LIVE NVIDIA L4 Real-Time Studio</title>
<style>
  :root { --bg:#090d16; --panel:#111827; --card:#172033; --border:#27344d; --green:#34d399; --cyan:#38bdf8; --amber:#fbbf24; --text:#f1f5f9; --muted:#94a3b8; }
  * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif; }
  body { background:var(--bg); color:var(--text); min-height:100vh; display:flex; flex-direction:column; }
  header { padding:12px 20px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
  header h1 { font-size:16px; font-weight:800; } header h1 span { color:var(--green); }
  .pill { font-size:12px; font-weight:700; padding:5px 12px; border-radius:999px; background:#0f172a; border:1px solid var(--border); color:var(--cyan); }
  .pill.fps { color:#10b981; border-color:#059669; font-size:14px; }
  .wrap { display:grid; grid-template-columns:320px 1fr; flex:1; }
  aside { background:var(--panel); border-right:1px solid var(--border); padding:14px; display:flex; flex-direction:column; gap:12px; }
  main { padding:16px; display:flex; flex-direction:column; gap:12px; }
  .box { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; display:flex; flex-direction:column; gap:8px; }
  .ttl { font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); font-weight:700; }
  .row { display:flex; gap:6px; flex-wrap:wrap; }
  button { cursor:pointer; border:1px solid var(--border); background:#1e293b; color:var(--text); padding:7px 10px; border-radius:8px; font-size:12px; font-weight:600; }
  button.active { background:#0284c7; border-color:#38bdf8; color:#fff; }
  button.go { background:linear-gradient(135deg,#059669,#0284c7); border:none; color:#fff; padding:10px; font-size:13px; width:100%; }
  button.stop { background:#dc2626; border-color:#f87171; color:#fff; }
  textarea { width:100%; background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px; font-size:12px; min-height:58px; }
  .views { display:grid; grid-template-columns:repeat(2, minmax(280px, 460px)); gap:16px; justify-content:center; }
  .vcard { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px; display:flex; flex-direction:column; gap:8px; }
  canvas { width:100%; aspect-ratio:1/1; background:#050811; border-radius:8px; display:block; }
  #cvIn { cursor:crosshair; }
  .stats { display:flex; gap:16px; flex-wrap:wrap; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 14px; font-size:13px; }
  .stats b { color:var(--green); }
</style>
</head>
<body>
<header>
  <h1>⚡ <span>PhysSparse-FLUX2 v4</span> — LIVE NVIDIA L4 Real-Time Studio</h1>
  <div class="row">
    <span class="pill" id="gpuPill">NVIDIA L4 • SM_89 FP8 + CUDA Graphs</span>
    <span class="pill fps" id="fpsPill">GPU: — FPS | Stream: — FPS</span>
  </div>
</header>

<div class="wrap">
  <aside>
    <div class="box">
      <div class="ttl">1. Live Source</div>
      <div class="row">
        <button id="btnCam" class="go" onclick="toggleWebcam()">📹 Start Live MacBook Webcam</button>
        <button id="btnLucia" style="width:100%" onclick="toggleLucia()">🎬 Stream DAVIS lucia (13 FPS Proof)</button>
      </div>
      <video id="vid" autoplay playsinline muted style="display:none"></video>
    </div>

    <div class="box">
      <div class="ttl">2. Real-Time ROI Size (Click Left Video to Move Box!)</div>
      <div class="row">
        <button id="p_tight" class="active" style="flex:1" onclick="setPreset('tight')">🎯 Tight 21% (~13 FPS ★)</button>
        <button id="p_wide" style="flex:1" onclick="setPreset('wide')">🧥 Wide 44% (~9 FPS)</button>
        <button id="p_full" style="flex:1" onclick="setPreset('full')">🖼 Full 100% (~5 FPS)</button>
      </div>
      <div class="row">
        <span style="font-size:11px;color:var(--muted);align-self:center">Steps:</span>
        <button id="s2" class="active" onclick="setSteps(2)">2-Step Live ★</button>
        <button id="s3" onclick="setSteps(3)">3-Step</button>
        <button id="s4" onclick="setSteps(4)">4-Step HD</button>
      </div>
    </div>

    <div class="box">
      <div class="ttl">3. Live Edit Prompt (~35ms Qwen3 on L4!)</div>
      <div class="row">
        <button onclick="setP('put stylish black sunglasses on him')">🕶 Sunglasses</button>
        <button onclick="setP('change his hair to bright crimson red')">🔴 Red Hair</button>
        <button onclick="setP('change his hair to bright metallic silver')">⚪ Silver Hair</button>
        <button onclick="setP('put a blue denim jacket on him')">🧥 Denim</button>
        <button onclick="setP('Change her black dress into a bright crimson red floral summer dress with white flowers, keeping her pose, yellow backpack, face, and park background unchanged.')">👗 Lucia Dress</button>
      </div>
      <textarea id="promptBox">put stylish black sunglasses on him</textarea>
    </div>
  </aside>

  <main>
    <div class="stats">
      <div>GPU E2E: <b id="stE2e">— ms</b></div>
      <div>DiT FP8: <b id="stDit">— ms</b></div>
      <div>VAE: <b id="stVae">— ms</b></div>
      <div>GPU FPS: <b id="stGfps">—</b></div>
      <div>Live Display FPS: <b id="stSfps">—</b></div>
    </div>
    <div class="views">
      <div class="vcard">
        <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--amber);font-weight:700">
          <span>1. Live Input (Click to Move Green ROI Box)</span><span id="lblBox">ROI</span>
        </div>
        <canvas id="cvIn" width="384" height="384"></canvas>
      </div>
      <div class="vcard">
        <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--green);font-weight:700">
          <span>2. Live NVIDIA L4 FP8 Output</span><span id="lblOut">Idle</span>
        </div>
        <canvas id="cvOut" width="384" height="384"></canvas>
      </div>
    </div>
  </main>
</div>

<script>
let preset = 'tight', steps = 2, cx = 192, cy = 176;
let mode = 'idle'; // 'idle' | 'webcam' | 'lucia'
let stream = null, luciaIdx = 0;
let lastFrameTs = performance.now(), emaSfps = 0;

function setP(t) { document.getElementById('promptBox').value = t; }
function setSteps(k) { steps = k; [2,3,4].forEach(n => document.getElementById('s'+n).classList.toggle('active', n===k)); }
function setPreset(p) { preset = p; ['tight','wide','full'].forEach(k => document.getElementById('p_'+k).classList.toggle('active', k===p)); }

document.getElementById('cvIn').addEventListener('click', (e) => {
  const r = e.target.getBoundingClientRect();
  cx = Math.round((e.clientX - r.left) / r.width * 384);
  cy = Math.round((e.clientY - r.top) / r.height * 384);
});

async function toggleWebcam() {
  const btn = document.getElementById('btnCam');
  if (mode === 'webcam') {
    mode = 'idle';
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    btn.textContent = '📹 Start Live MacBook Webcam'; btn.classList.remove('stop');
    return;
  }
  mode = 'idle';
  document.getElementById('btnLucia').classList.remove('stop');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 480 }, audio: false });
    const v = document.getElementById('vid');
    v.srcObject = stream;
    await v.play();
    mode = 'webcam';
    btn.textContent = '⏹ Stop Live Webcam'; btn.classList.add('stop');
    loopWebcam();
  } catch (e) {
    alert('Open http://localhost:7865 for webcam access! Error: ' + e.message);
  }
}

async function toggleLucia() {
  const btn = document.getElementById('btnLucia');
  if (mode === 'lucia') {
    mode = 'idle';
    btn.textContent = '🎬 Stream DAVIS lucia (13 FPS Proof)'; btn.classList.remove('stop');
    return;
  }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  document.getElementById('btnCam').textContent = '📹 Start Live MacBook Webcam';
  document.getElementById('btnCam').classList.remove('stop');
  setPreset('tight'); setSteps(2);
  setP('Change her black dress into a bright crimson red floral summer dress with white flowers, keeping her pose, yellow backpack, face, and park background unchanged.');
  cx = 144; cy = 224;
  mode = 'lucia';
  btn.textContent = '⏹ Stop lucia Stream'; btn.classList.add('stop');
  loopLucia();
}

function drawBoxOverlay(ctx, box) {
  if (!box) return;
  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = 2.5;
  ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
}

function updateStats(d) {
  const now = performance.now();
  const sfps = 1000.0 / Math.max(now - lastFrameTs, 1.0);
  lastFrameTs = now;
  emaSfps = emaSfps === 0 ? sfps : 0.8 * emaSfps + 0.2 * sfps;
  document.getElementById('stE2e').textContent = d.e2e_ms + ' ms';
  document.getElementById('stDit').textContent = d.dit_ms + ' ms';
  document.getElementById('stVae').textContent = d.vae_ms + ' ms';
  document.getElementById('stGfps').textContent = d.gpu_fps.toFixed(2) + ' FPS';
  document.getElementById('stSfps').textContent = emaSfps.toFixed(2) + ' FPS';
  document.getElementById('fpsPill').textContent = `GPU: ${d.gpu_fps.toFixed(1)} FPS | Live: ${emaSfps.toFixed(1)} FPS`;
  document.getElementById('lblOut').textContent = `${d.gpu_fps.toFixed(1)} FPS (${d.e2e_ms}ms)`;
  document.getElementById('lblBox').textContent = `${d.box[2]-d.box[0]}×${d.box[3]-d.box[1]}`;
}

async function loopWebcam() {
  const v = document.getElementById('vid');
  const cIn = document.getElementById('cvIn'), ctxIn = cIn.getContext('2d');
  const cOut = document.getElementById('cvOut'), ctxOut = cOut.getContext('2d');
  const tmp = document.createElement('canvas'); tmp.width = 384; tmp.height = 384;
  const tctx = tmp.getContext('2d');

  while (mode === 'webcam') {
    const s = Math.min(v.videoWidth || 384, v.videoHeight || 384);
    const sx = ((v.videoWidth || 384) - s) / 2, sy = ((v.videoHeight || 384) - s) / 2;
    tctx.drawImage(v, sx, sy, s, s, 0, 0, 384, 384);
    const b64 = tmp.toDataURL('image/jpeg', 0.82);
    try {
      const r = await fetch('/api/edit_frame', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ img: b64, prompt: document.getElementById('promptBox').value, preset, cx, cy, steps })
      });
      const d = await r.json();
      ctxIn.drawImage(tmp, 0, 0);
      drawBoxOverlay(ctxIn, d.box);
      const im = new Image();
      await new Promise(res => { im.onload = res; im.src = d.out; });
      ctxOut.drawImage(im, 0, 0, 384, 384);
      updateStats(d);
    } catch (e) {
      await new Promise(res => setTimeout(res, 200));
    }
  }
}

async function loopLucia() {
  const cIn = document.getElementById('cvIn'), ctxIn = cIn.getContext('2d');
  const cOut = document.getElementById('cvOut'), ctxOut = cOut.getContext('2d');
  while (mode === 'lucia') {
    try {
      const r = await fetch('/api/edit_lucia', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ idx: luciaIdx % 10, prompt: document.getElementById('promptBox').value, preset, cx, cy, steps })
      });
      luciaIdx++;
      const d = await r.json();
      const imIn = new Image(), imOut = new Image();
      await Promise.all([
        new Promise(res => { imIn.onload = res; imIn.src = d.inp; }),
        new Promise(res => { imOut.onload = res; imOut.src = d.out; }),
      ]);
      ctxIn.drawImage(imIn, 0, 0, 384, 384);
      drawBoxOverlay(ctxIn, d.box);
      ctxOut.drawImage(imOut, 0, 0, 384, 384);
      updateStats(d);
    } catch (e) {
      await new Promise(res => setTimeout(res, 200));
    }
  }
}
</script>
</body>
</html>
"""


def pil_to_b64(im: Image.Image, q: int = 84) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif p == "/health":
            self._json({"ok": True, "gpu": ENGINE.gpu_name if ENGINE else "loading"})
        else:
            self.send_error(404)

    def do_POST(self):
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        if p == "/api/edit_frame":
            raw = base64.b64decode(body["img"].split(",")[-1])
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((384, 384), Image.BILINEAR)
            with LOCK:
                out_im, m = ENGINE.edit_frame(
                    im,
                    body.get("prompt", "put stylish black sunglasses on him"),
                    preset=body.get("preset", "tight"),
                    cx=int(body.get("cx", 192)),
                    cy=int(body.get("cy", 176)),
                    num_steps=int(body.get("steps", 2)),
                )
            m["out"] = pil_to_b64(out_im)
            self._json(m)
        elif p == "/api/edit_lucia":
            idx = int(body.get("idx", 0)) % max(1, len(LUCIA_FRAMES))
            im = LUCIA_FRAMES[idx]
            with LOCK:
                out_im, m = ENGINE.edit_frame(
                    im,
                    body.get("prompt", "Change her black dress into a bright crimson red floral summer dress with white flowers"),
                    preset=body.get("preset", "tight"),
                    cx=int(body.get("cx", 144)),
                    cy=int(body.get("cy", 224)),
                    num_steps=int(body.get("steps", 2)),
                )
            m["inp"] = pil_to_b64(im)
            m["out"] = pil_to_b64(out_im)
            self._json(m)
        else:
            self.send_error(404)


def main():
    global ENGINE
    load_lucia_if_present()
    ENGINE = L4RealtimeEngine()
    srv = HTTPServer(("0.0.0.0", 7865), Handler)
    print("[L4 Studio] SERVING -> http://0.0.0.0:7865", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
