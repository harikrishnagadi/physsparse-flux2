"""AnchorFlow-Teacher (860M DreamShaper-8 / RealisticVision) — Stage-1 Multi-Step Video Editing Teacher.

Uses the exact same conditioning architecture as AnchorFlow-ANE (318M Student):
  1. 12-channel Channel-Concat Input: [z_t, z_src, z_prev] (1x attention sequence length)
  2. Full Cached Reference-KV Self-Attention across ALL 16 attn1 layers of the 860M SD-1.5 UNet
     (precomputed once from Anchor E_0, with static-graph anchor_on dropout gate)
  3. Shared TAESD Latent Space (GatedSkipTAESD, scaling_factor=1.0, std~0.90) — 100% identical latent
     space to our 318M IDKiro/sdxs-512-dreamshaper ANE Student for seamless Stage-2 DMD2 distillation!
  4. Native DDPM epsilon-prediction across t in [0..999] (zero step-0 shock: starts at ~0.14 MSE loss!).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor

from anchorflow_ane import AnchorKVContext, AnchorSelfAttnProcessor, expand_conv_in_to_12ch
from genedit_ane import GatedSkipTAESD


class AnchorFlowTeacher(nn.Module):
    """860M Multi-Step Video-Editing Teacher (Lykon/dreamshaper-8 or RealisticVision + TAESD-Skip)."""

    def __init__(self, unet: UNet2DConditionModel, taesd: nn.Module):
        super().__init__()
        expand_conv_in_to_12ch(unet)
        unet.set_attn_processor(AttnProcessor())
        self.unet = unet
        self.vae = GatedSkipTAESD(taesd)

        # Dynamically discover and hook ALL self-attention (attn1) layers (16 in SD-1.5, 6 in SDXS)
        self.kv_ctx = AnchorKVContext()
        procs = dict(self.unet.attn_processors)
        self.attn1_keys: List[str] = sorted([k for k in procs.keys() if k.endswith(".attn1.processor")])
        for idx, key in enumerate(self.attn1_keys):
            procs[key] = AnchorSelfAttnProcessor(idx, self.kv_ctx)
        self.unet.set_attn_processor(procs)

    @classmethod
    def from_pretrained(
        cls,
        teacher_unet_id: str = "Lykon/dreamshaper-8",
        taesd_pipe_id: str = "IDKiro/sdxs-512-dreamshaper",
    ):
        # Load shared TAESD + CLIP tokenizer/text_encoder from SDXS (100% same latent & CLIP space!)
        base_pipe = StableDiffusionPipeline.from_pretrained(taesd_pipe_id, torch_dtype=torch.float32)
        taesd = base_pipe.vae
        tokenizer = base_pipe.tokenizer
        text_encoder = base_pipe.text_encoder
        del base_pipe

        # Load full 860M photorealistic multi-step UNet + standard DDPM beta schedule
        unet = UNet2DConditionModel.from_pretrained(teacher_unet_id, subfolder="unet", torch_dtype=torch.float32)
        scheduler = DDPMScheduler.from_pretrained(teacher_unet_id, subfolder="scheduler")
        model = cls(unet, taesd)
        return model, tokenizer, text_encoder, scheduler

    def extract_anchor_kv(
        self, anchor_img_m11: torch.Tensor, cond_tokens: torch.Tensor
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Run ONCE per anchor frame E_0 -> returns (kv_k_dict, kv_v_dict) across all attn1 layers."""
        B = anchor_img_m11.shape[0]
        z_anc, _ = self.vae.encode(anchor_img_m11)
        x_in = torch.cat([z_anc, z_anc, z_anc], dim=1)
        t_zero = torch.zeros((B,), dtype=torch.long, device=z_anc.device)

        self.kv_ctx.mode = "extract"
        self.kv_ctx.extracted_k.clear()
        self.kv_ctx.extracted_v.clear()
        _ = self.unet(x_in, t_zero, encoder_hidden_states=cond_tokens, return_dict=False)[0]
        self.kv_ctx.mode = "off"

        return dict(self.kv_ctx.extracted_k), dict(self.kv_ctx.extracted_v)

    def predict_eps(
        self,
        z_t: torch.Tensor,
        z_src: torch.Tensor,
        z_prev: torch.Tensor,
        timesteps: torch.Tensor,
        cond_tokens: torch.Tensor,
        kv_k: Dict[int, torch.Tensor],
        kv_v: Dict[int, torch.Tensor],
        anchor_on: torch.Tensor,
    ) -> torch.Tensor:
        """Predict DDPM noise epsilon given noisy z_t, live z_src, history z_prev, and Anchor KV."""
        self.kv_ctx.mode = "inject"
        self.kv_ctx.anchor_on = anchor_on
        self.kv_ctx.inject_k = kv_k
        self.kv_ctx.inject_v = kv_v

        x_in = torch.cat([z_t, z_src, z_prev], dim=1)
        eps = self.unet(x_in, timesteps, encoder_hidden_states=cond_tokens, return_dict=False)[0]
        return eps
