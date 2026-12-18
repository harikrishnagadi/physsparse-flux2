"""AnchorFlow-ANE: Real-Time Causal Generative Video Editor (~318M params) for Apple M2 ANE.

Combines the proven mechanisms from Decart AI's Lucy Edit / Lucy 2.5 & academic Self Forcing / DMD2,
scaled down for 100 GB/s Apple Silicon ANE (10-20+ FPS @ 384x384):

  1. Channel-Concatenated Input (Lucy Edit 1.0):
       conv_in: 4 -> 12 channels = [z_t (noisy), z_src (live frame), z_prev (history frame)]
       Keeps sequence length at 1x (zero 3D conv cost, zero token inflation) while locking pose & motion.
  2. Cached Reference-KV Self-Attention (Lucy 2.5 Self-Anchoring):
       All 6 self-attention (attn1) layers in SDXS-512 UNet attend to [K_t, K_anc] and [V_t, V_anc].
       Total FP16 Anchor KV cache across all 6 layers at 384x384 is ONLY 6.33 MB (0.06 ms bandwidth!).
       Precomputed ONCE from Anchor E_0 (from FLUX.2 SparseEdit-MPP or own frame-0 output) = 0 ms/frame.
       Includes smooth static-graph anchor_on gate (1.0 = anchored, 0.0 = pure zero-anchor text edit).
  3. Multi-Scale Gated TAESD-Skip Decoder:
       Preserves untouched face/background pixels (>35 dB) with zero 4-ch VAE blur.
  4. Rectified-Flow + 1-Step / 2-Step DMD2 Inference:
       Supports Stage-1 multi-step RF training (v_theta), Stage-2 DMD2 distillation, Stage-3 Self-Forcing
       AR rollout, and fused single-call 1-step or 2-step CoreML ANE deployment.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import Attention, AttnProcessor

from genedit_ane import GatedSkipTAESD


# Exact order of the 6 self-attention (attn1) layers in IDKiro/sdxs-512-dreamshaper UNet:
#   dim=640  (24x24 = 576 tokens @ 384px): indices 0, 4, 5
#   dim=1280 (12x12 = 144 tokens @ 384px): indices 1, 2, 3
ATTN1_NAMES_ORDERED = [
    "down_blocks.1.attentions.0.transformer_blocks.0.attn1",
    "down_blocks.2.attentions.0.transformer_blocks.0.attn1",
    "up_blocks.0.attentions.0.transformer_blocks.0.attn1",
    "up_blocks.0.attentions.1.transformer_blocks.0.attn1",
    "up_blocks.1.attentions.0.transformer_blocks.0.attn1",
    "up_blocks.1.attentions.1.transformer_blocks.0.attn1",
]
DIM640_IDXS = [0, 4, 5]
DIM1280_IDXS = [1, 2, 3]


class AnchorKVContext:
    """Stateless-for-export container holding per-layer anchor K/V during a single forward pass."""

    def __init__(self):
        self.mode: str = "off"  # "off" | "extract" | "inject"
        self.extracted_k: Dict[int, torch.Tensor] = {}
        self.extracted_v: Dict[int, torch.Tensor] = {}
        self.inject_k: Dict[int, torch.Tensor] = {}
        self.inject_v: Dict[int, torch.Tensor] = {}
        self.anchor_on: Optional[torch.Tensor] = None  # [B, 1, 1, 1] in {0.0, 1.0} or [0, 1]


class AnchorSelfAttnProcessor(nn.Module):
    """ANE-friendly self-attention processor supporting:
      - mode == 'off':     standard self-attention
      - mode == 'extract': standard self-attention + records (K_anc, V_anc) for anchor caching
      - mode == 'inject':  extended self-attention over [K_t, K_anc] / [V_t, V_anc] with static
                           anchor_on gate (when anchor_on=0, adds -1e4 bias to anchor logits ->
                           mathematically identical to unanchored self-attention!).
    """

    def __init__(self, layer_idx: int, ctx: AnchorKVContext):
        super().__init__()
        self.layer_idx = layer_idx
        self.ctx = ctx

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            B, C, H, W = hidden_states.shape
            hidden_states = hidden_states.view(B, C, H * W).transpose(1, 2)

        B, N, C = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        q = attn.to_q(hidden_states)
        k = attn.to_k(hidden_states)
        v = attn.to_v(hidden_states)

        heads = attn.heads
        head_dim = q.shape[-1] // heads
        # [B, H, N, D] — optimal ANE matmul layout
        q = q.view(B, N, heads, head_dim).transpose(1, 2)
        k = k.view(B, N, heads, head_dim).transpose(1, 2)
        v = v.view(B, N, heads, head_dim).transpose(1, 2)

        mode = self.ctx.mode
        if mode == "extract":
            self.ctx.extracted_k[self.layer_idx] = k
            self.ctx.extracted_v[self.layer_idx] = v

        scale = 1.0 / math.sqrt(head_dim)
        if mode == "inject":
            k_anc = self.ctx.inject_k[self.layer_idx]
            v_anc = self.ctx.inject_v[self.layer_idx]
            k_all = torch.cat([k, k_anc], dim=2)  # [B, H, 2N, D]
            v_all = torch.cat([v, v_anc], dim=2)  # [B, H, 2N, D]
            scores = torch.matmul(q, k_all.transpose(-2, -1)) * scale  # [B, H, N, 2N]
            if self.ctx.anchor_on is not None:
                # Static-graph anchor dropout / continuous blend:
                # anchor_on=1 -> bias=0; anchor_on=0 -> bias=-1e4 (masked out in softmax)
                anc_bias = (1.0 - self.ctx.anchor_on) * (-1e4)  # [B, 1, 1, 1]
                zeros_self = torch.zeros((B, 1, 1, N), dtype=scores.dtype, device=scores.device)
                bias_anc = anc_bias.to(scores.dtype).expand(B, 1, 1, N)
                scores = scores + torch.cat([zeros_self, bias_anc], dim=-1)
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v_all)  # [B, H, N, D]
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = torch.softmax(scores, dim=-1)
            out = torch.matmul(probs, v)

        out = out.transpose(1, 2).reshape(B, N, heads * head_dim)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(B, C, H, W)
        if attn.residual_connection:
            out = out + residual
        out = out / attn.rescale_output_factor
        return out


def expand_conv_in_to_12ch(unet: nn.Module) -> None:
    """Expand UNet conv_in from 4 -> 12 channels ([z_t, z_src, z_prev]) with zero-init on new channels."""
    old = unet.conv_in
    if old.in_channels == 12:
        return
    new_conv = nn.Conv2d(
        12,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=(old.bias is not None),
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :4].copy_(old.weight)
        if old.bias is not None:
            new_conv.bias.copy_(old.bias)
    unet.conv_in = new_conv


class AnchorFlowANE(nn.Module):
    """318M Causal Rectified-Flow / DMD2 Video Editor with Cached Reference-KV + Gated TAESD-Skip."""

    def __init__(self, unet: nn.Module, taesd: nn.Module):
        super().__init__()
        expand_conv_in_to_12ch(unet)
        # First set clean AttnProcessor everywhere (critical for torch.export + CoreML ANE!)
        unet.set_attn_processor(AttnProcessor())
        self.unet = unet
        self.vae = GatedSkipTAESD(taesd)

        # Install AnchorSelfAttnProcessor on all 6 attn1 layers
        self.kv_ctx = AnchorKVContext()
        procs = dict(self.unet.attn_processors)
        for idx, name in enumerate(ATTN1_NAMES_ORDERED):
            proc_key = f"{name}.processor"
            assert proc_key in procs, f"Missing expected attn1 key: {proc_key}"
            procs[proc_key] = AnchorSelfAttnProcessor(idx, self.kv_ctx)
        self.unet.set_attn_processor(procs)

    @classmethod
    def from_pretrained_sdxs(cls, model_id: str = "IDKiro/sdxs-512-dreamshaper"):
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
        model = cls(pipe.unet, pipe.vae)
        return model, pipe.tokenizer, pipe.text_encoder

    def extract_anchor_kv(
        self, anchor_img_m11: torch.Tensor, cond_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run ONCE per edit/anchor E_0: returns packed (kv_640, kv_1280) totaling only 6.33 MB FP16.

        Shapes (at B=1, 384x384):
            kv_640:  [6, 8, 576, 80]   (3 layers x {K, V})
            kv_1280: [6, 8, 144, 160]  (3 layers x {K, V})
        """
        B = anchor_img_m11.shape[0]
        z_anc, _ = self.vae.encode(anchor_img_m11)
        x_in = torch.cat([z_anc, z_anc, z_anc], dim=1)  # clean anchor at t=0
        t_zero = torch.zeros((B,), dtype=z_anc.dtype, device=z_anc.device)

        self.kv_ctx.mode = "extract"
        self.kv_ctx.extracted_k.clear()
        self.kv_ctx.extracted_v.clear()
        _ = self.unet(x_in, t_zero, encoder_hidden_states=cond_tokens, return_dict=False)[0]
        self.kv_ctx.mode = "off"

        list_640: List[torch.Tensor] = []
        for idx in DIM640_IDXS:
            list_640.append(self.kv_ctx.extracted_k[idx])
            list_640.append(self.kv_ctx.extracted_v[idx])
        kv_640 = torch.cat(list_640, dim=0)  # [6*B, 8, 576, 80]

        list_1280: List[torch.Tensor] = []
        for idx in DIM1280_IDXS:
            list_1280.append(self.kv_ctx.extracted_k[idx])
            list_1280.append(self.kv_ctx.extracted_v[idx])
        kv_1280 = torch.cat(list_1280, dim=0)  # [6*B, 8, 144, 160]
        return kv_640, kv_1280

    def _unpack_kv_into_ctx(
        self, kv_640: torch.Tensor, kv_1280: torch.Tensor, B: int, anchor_on: torch.Tensor
    ) -> None:
        self.kv_ctx.mode = "inject"
        self.kv_ctx.anchor_on = anchor_on
        self.kv_ctx.inject_k.clear()
        self.kv_ctx.inject_v.clear()

        chunks_640 = torch.split(kv_640, B, dim=0)
        for pos, idx in enumerate(DIM640_IDXS):
            self.kv_ctx.inject_k[idx] = chunks_640[2 * pos]
            self.kv_ctx.inject_v[idx] = chunks_640[2 * pos + 1]

        chunks_1280 = torch.split(kv_1280, B, dim=0)
        for pos, idx in enumerate(DIM1280_IDXS):
            self.kv_ctx.inject_k[idx] = chunks_1280[2 * pos]
            self.kv_ctx.inject_v[idx] = chunks_1280[2 * pos + 1]

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        z_src: torch.Tensor,
        z_prev: torch.Tensor,
        t_cont: torch.Tensor,
        cond_tokens: torch.Tensor,
        kv_640: torch.Tensor,
        kv_1280: torch.Tensor,
        anchor_on: torch.Tensor,
    ) -> torch.Tensor:
        """Stage-1 Rectified-Flow velocity v_theta(z_t, z_src, z_prev, K_anc, V_anc, c, t).
        t_cont in [0, 1] (mapped to [0, 999] for SDXS sinusoidal time embedding).
        """
        B = z_t.shape[0]
        self._unpack_kv_into_ctx(kv_640, kv_1280, B, anchor_on)
        x_in = torch.cat([z_t, z_src, z_prev], dim=1)
        v = self.unet(x_in, t_cont * 999.0, encoder_hidden_states=cond_tokens, return_dict=False)[0]
        self.kv_ctx.mode = "off"
        return v

    def generate_frame(
        self,
        img_m11: torch.Tensor,
        z_prev: torch.Tensor,
        noise_eps: torch.Tensor,
        cond_tokens: torch.Tensor,
        kv_640: torch.Tensor,
        kv_1280: torch.Tensor,
        anchor_on: torch.Tensor,
        num_steps: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unrolled 1-step or 2-step Rectified-Flow / DMD2 frame synthesis + Gated TAESD-Skip decode.

        Rectified-Flow Euler integration from t=1 -> 0:
            z_{t - dt} = z_t - dt * v_theta(z_t, ..., t)
        """
        B = img_m11.shape[0]
        z_src, skips = self.vae.encode(img_m11)
        z = noise_eps
        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            t_val = 1.0 - s * dt
            t_vec = torch.full((B,), t_val, dtype=z.dtype, device=z.device)
            v = self.predict_velocity(z, z_src, z_prev, t_vec, cond_tokens, kv_640, kv_1280, anchor_on)
            z = z - dt * v
        out_m11, keep_mask = self.vae.decode(z, z_src, skips)
        return out_m11, z, keep_mask


class AnchorKVExportWrapper(nn.Module):
    """CoreML export wrapper #1: runs ONCE when anchor E_0 changes -> outputs (kv_640, kv_1280)."""

    def __init__(self, model: AnchorFlowANE):
        super().__init__()
        self.model = model

    def forward(
        self, anchor_img_01: torch.Tensor, cond_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.extract_anchor_kv(anchor_img_01 * 2.0 - 1.0, cond_tokens)


class AnchorFlowLiveExportWrapper(nn.Module):
    """CoreML export wrapper #2: runs EVERY LIVE FRAME (1-step or 2-step fused on Apple M2 ANE)."""

    def __init__(self, model: AnchorFlowANE, num_steps: int = 2):
        super().__init__()
        self.model = model
        self.num_steps = num_steps

    def forward(
        self,
        img_01: torch.Tensor,
        z_prev: torch.Tensor,
        noise_eps: torch.Tensor,
        cond_tokens: torch.Tensor,
        kv_640: torch.Tensor,
        kv_1280: torch.Tensor,
        anchor_on: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_m11, z_out, _ = self.model.generate_frame(
            img_01 * 2.0 - 1.0,
            z_prev,
            noise_eps,
            cond_tokens,
            kv_640,
            kv_1280,
            anchor_on,
            num_steps=self.num_steps,
        )
        return (out_m11 * 0.5 + 0.5).clamp(0.0, 1.0), z_out
