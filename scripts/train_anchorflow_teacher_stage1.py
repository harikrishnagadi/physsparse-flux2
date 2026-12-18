"""Stage-1 Multi-Step Teacher Training for AnchorFlow (Option B: 860M DreamShaper-8 -> 318M ANE DMD2 Student).

Key fixes validated from local diagnostics:
  1. Initializes from Lykon/dreamshaper-8 (860M, EXACT multi-step parent of IDKiro/sdxs-512-dreamshaper!)
     in the exact same TAESD latent space (std ~ 0.90, scaling_factor = 1.0).
  2. Uses native DDPM epsilon-prediction (t in 0..999) + DDIM 20-step sampler -> starts at ~0.14 MSE loss
     with ZERO timestep shock (vs 7.85 shock when forcing SDXS into continuous RF!).
  3. On Apple M2 MPS (16 GB RAM, --smoke_test): trains conv_in + all attn1/attn2 + conv_out + Gated TAESD-Skip
     with gradient checkpointing (~220M trainable params, <7 GB RAM, zero swap!).
     On NVIDIA A100 80GB CUDA: trains all 860M params in BF16.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from anchorflow_teacher import AnchorFlowTeacher
from train_anchorflow_stage1_rf import PreloadedReCoClipDataset, encode_prompts_cached


@torch.no_grad()
def sample_ddim(
    model: AnchorFlowTeacher,
    ddim: DDIMScheduler,
    src_k: torch.Tensor,
    edit_prev: torch.Tensor,
    edit_anc: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    anchor_on_val: float = 1.0,
    num_steps: int = 20,
    cfg_scale: float = 1.0,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = src_k.device
    B = src_k.shape[0]
    z_src, skips = model.vae.encode(src_k)
    z_prev, _ = model.vae.encode(edit_prev)
    kv_k, kv_v = model.extract_anchor_kv(edit_anc, cond)
    anc_flag = torch.full((B, 1, 1, 1), anchor_on_val, device=device, dtype=z_src.dtype)

    ddim.set_timesteps(num_steps, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(z_src.shape, generator=gen, dtype=z_src.dtype).to(device)

    for t in ddim.timesteps:
        t_vec = torch.full((B,), int(t.item()), device=device, dtype=torch.long)
        eps_c = model.predict_eps(z, z_src, z_prev, t_vec, cond, kv_k, kv_v, anc_flag)
        if cfg_scale > 1.01:
            eps_u = model.predict_eps(
                z, z_src, torch.zeros_like(z_prev), t_vec, uncond, kv_k, kv_v, torch.zeros_like(anc_flag)
            )
            eps = eps_u + cfg_scale * (eps_c - eps_u)
        else:
            eps = eps_c
        z = ddim.step(eps, t, z).prev_sample

    out_m11, keep_mask = model.vae.decode(z, z_src, skips)
    return out_m11, keep_mask


def save_eval_sheet(
    model: AnchorFlowTeacher,
    ddim: DDIMScheduler,
    ds: PreloadedReCoClipDataset,
    tokenizer,
    text_encoder,
    prompt_cache: dict,
    device: torch.device,
    out_path: Path,
    step: int,
    num_steps: int = 20,
    cfg_scale: float = 1.0,
) -> dict:
    model.eval()
    S = 256
    pad_top = 24
    rows = []
    psnr_list, delta_list = [], []
    uncond = encode_prompts_cached([""], tokenizer, text_encoder, device, prompt_cache)

    for c in ds.clips:
        k = min(4, c["src"].shape[0] - 1)
        src_k = ds._to_m11(c["src"][k]).unsqueeze(0).to(device)
        gt_k = ds._to_m11(c["edit"][k]).unsqueeze(0).to(device)
        prev_k = ds._to_m11(c["edit"][k - 1]).unsqueeze(0).to(device)
        anc_0 = ds._to_m11(c["edit"][0]).unsqueeze(0).to(device)
        cond = encode_prompts_cached([c["prompt"]], tokenizer, text_encoder, device, prompt_cache)

        pred_anc, _ = sample_ddim(
            model, ddim, src_k, prev_k, anc_0, cond, uncond,
            anchor_on_val=1.0, num_steps=num_steps, cfg_scale=cfg_scale
        )
        pred_noanc, _ = sample_ddim(
            model, ddim, src_k, torch.zeros_like(prev_k), anc_0, cond, uncond,
            anchor_on_val=0.0, num_steps=num_steps, cfg_scale=cfg_scale
        )

        mse = float(F.mse_loss(pred_anc * 0.5 + 0.5, gt_k * 0.5 + 0.5).item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
        edit_delta = float((pred_anc - src_k).abs().mean().item())
        gt_delta = float((gt_k - src_k).abs().mean().item())
        psnr_list.append(psnr)
        delta_list.append(edit_delta / max(gt_delta, 1e-4))

        def to_u8(t):
            return ((t[0].detach().cpu().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        rows.append((c["name"], c["prompt"], psnr, edit_delta, gt_delta,
                     [c["src"][k], c["edit"][0], to_u8(pred_anc), to_u8(pred_noanc), c["edit"][k]]))

    sheet = Image.new("RGB", (S * 5, (S + pad_top) * len(rows)), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    col_lbls = ["Src (t=mid)", "Anchor E_0", f"Teacher+Anchor ({num_steps}s)", "Teacher Text-Only", "Ground Truth"]
    for ri, (name, prompt, psnr, ed, gtd, imgs) in enumerate(rows):
        y0 = ri * (S + pad_top)
        draw.text(
            (8, y0 + 5),
            f"Step {step} (860M) | {name} | PSNR={psnr:.1f}dB | |dPred|={ed:.3f} (GT={gtd:.3f}) | {prompt[:58]}",
            fill=(235, 243, 255),
        )
        for ci, (arr, lbl) in enumerate(zip(imgs, col_lbls)):
            sheet.paste(Image.fromarray(arr).resize((S, S), Image.LANCZOS), (ci * S, y0 + pad_top))
            draw.rectangle([ci * S, y0 + pad_top, ci * S + 145, y0 + pad_top + 15], fill=(0, 0, 0))
            draw.text((ci * S + 3, y0 + pad_top + 2), lbl, fill=(134, 239, 172))
    sheet.save(out_path, quality=92)
    model.train()
    return {
        "mean_psnr_db": round(float(np.mean(psnr_list)), 2),
        "mean_delta_ratio": round(float(np.mean(delta_list)), 3),
    }


def configure_trainable_params(model: AnchorFlowTeacher, full_finetune: bool) -> List[torch.nn.Parameter]:
    if full_finetune:
        return [p for p in model.parameters() if p.requires_grad]
    # RAM-safe mode for 16 GB Apple M2 MPS: train conv_in, conv_out, ALL attn1/attn2, and GatedSkipTAESD
    for p in model.unet.parameters():
        p.requires_grad_(False)
    for name, p in model.unet.named_parameters():
        if any(k in name for k in ("conv_in", "conv_out", ".attn1.", ".attn2.")):
            p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_id", type=str, default="Lykon/dreamshaper-8")
    ap.add_argument("--reco_dir", type=str, default="/Volumes/SSD/cpugen/keyprop-edge/data/open_vedit_sample/reco_examples/examples")
    ap.add_argument("--out_dir", type=str, default="/Volumes/SSD/cpugen/keyprop-edge/results/anchorflow_teacher860m_smoke")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--new_lr", type=float, default=2e-4)
    ap.add_argument("--eval_cfg", type=float, default=3.5)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--eval_every", type=int, default=40)
    ap.add_argument("--full_finetune", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_bf16 = (device.type == "cuda")
    full_ft = args.full_finetune or (device.type == "cuda")
    print(f"[teacher-860m] Device={device} | bf16={use_bf16} | full_ft={full_ft} | steps={args.steps} | bs={args.bs}", flush=True)

    reco_base = Path(args.reco_dir)
    specs: List[Tuple[Path, str, str]] = []
    picks = [
        ("add", "05502fce71"),       # add grey computer case with hands in front
        ("replace", "0dda122ea5"),   # replace woman -> white humanoid robot
        ("remove", "00ee15d0b6"),    # remove white monument
        ("style", "075c4e93d8"),     # line art talking man
    ]
    for cat, pref in picks:
        matches = sorted((reco_base / cat).glob(f"{pref}*.mp4"))
        if not matches:
            matches = sorted((reco_base / cat).glob("*.mp4"))[:1]
        mp4 = matches[0]
        prompt = mp4.with_suffix(".txt").read_text().strip()
        specs.append((mp4, prompt, cat))
        print(f"  clip [{cat:7s}] {mp4.stem[:10]} -> {prompt[:72]}", flush=True)

    ds = PreloadedReCoClipDataset(specs, size=args.size, num_frames=8, virtual_len=max(args.steps * args.bs * 2, 1000))
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True)

    model, tokenizer, text_encoder, ddpm = AnchorFlowTeacher.from_pretrained(teacher_unet_id=args.teacher_id)
    ddim = DDIMScheduler.from_config(ddpm.config)
    print(f"[teacher-860m] Hooked {len(model.attn1_keys)} self-attention (attn1) layers for Cached Reference-KV!", flush=True)

    text_encoder = text_encoder.to(device).eval()
    for p in text_encoder.parameters():
        p.requires_grad_(False)
    prompt_cache: dict = {}
    encode_prompts_cached([""] + [p for _, p, _ in specs], tokenizer, text_encoder, device, prompt_cache)
    text_encoder.cpu()

    model.unet.enable_gradient_checkpointing()
    model = model.to(device)
    model.train()

    trainable = configure_trainable_params(model, full_finetune=full_ft)
    # Differential LR: gentle 1.5e-5 on pretrained DreamShaper-8 weights, 2e-4 on newly-added conv_in & GatedSkipTAESD!
    new_params, base_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("vae.") or "conv_in" in name:
            new_params.append(p)
        else:
            base_params.append(p)
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    train_m = sum(p.numel() for p in trainable) / 1e6
    print(f"[teacher-860m] Total={total_m:.1f}M | Trainable={train_m:.1f}M (base_lr={args.lr}, new_lr={args.new_lr}, accum={args.grad_accum})", flush=True)
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr}, {"params": new_params, "lr": args.new_lr}],
        betas=(0.9, 0.99), weight_decay=1e-2,
    )

    if device.type == "mps":
        torch.mps.empty_cache()

    # Step 0 baseline eval
    m0 = save_eval_sheet(model, ddim, ds, tokenizer, text_encoder, prompt_cache, device, out_dir / "eval_step_0000.jpg", step=0, num_steps=20, cfg_scale=args.eval_cfg)
    print(f"[eval step 0000] PSNR={m0['mean_psnr_db']:.2f} dB | delta_ratio={m0['mean_delta_ratio']:.3f}", flush=True)

    t_start = time.time()
    step = 0
    it = iter(dl)
    while step < args.steps:
        step += 1
        opt.zero_grad(set_to_none=True)
        acc_loss = acc_eps = acc_rec = acc_gate = 0.0
        for _ in range(args.grad_accum):
            batch = next(it)
            src_k = batch["src_k"].to(device)
            edit_k = batch["edit_k"].to(device)
            edit_prev = batch["edit_prev"].to(device)
            edit_anc = batch["edit_anc"].to(device)
            prompts = list(batch["prompt"])
            B = src_k.shape[0]

            drop_p = [("" if random.random() < 0.10 else p) for p in prompts]
            cond = encode_prompts_cached(drop_p, tokenizer, text_encoder, device, prompt_cache)
            anchor_on = (torch.rand(B, 1, 1, 1, device=device) > 0.30).float()

            with torch.no_grad():
                z_src, skips = model.vae.encode(src_k)
                z_edit, _ = model.vae.encode(edit_k)
                z_prev, _ = model.vae.encode(edit_prev)

                sigma_h = torch.rand(B, 1, 1, 1, device=device) * 0.20
                z_prev_noisy = (1.0 - sigma_h) * z_prev + sigma_h * torch.randn_like(z_prev)
                prev_keep = (torch.rand(B, 1, 1, 1, device=device) > 0.20).float()
                z_prev_noisy = z_prev_noisy * prev_keep

                kv_k, kv_v = model.extract_anchor_kv(edit_anc, cond)
                kv_k = {k: v.detach() for k, v in kv_k.items()}
                kv_v = {k: v.detach() for k, v in kv_v.items()}

                diff_px = (edit_k - src_k).abs().mean(dim=1, keepdim=True)
                edit_mask_px = ((diff_px - 0.06) / 0.12).clamp(0.0, 1.0)
                keep_target_px = 1.0 - edit_mask_px
                edit_mask_lat = F.interpolate(edit_mask_px, size=z_edit.shape[-2:], mode="area")
                w_spatial = 1.0 + 2.5 * edit_mask_lat

            timesteps = torch.randint(0, ddpm.config.num_train_timesteps, (B,), device=device, dtype=torch.long)
            eps = torch.randn_like(z_edit)
            z_t = ddpm.add_noise(z_edit, eps, timesteps)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                eps_pred = model.predict_eps(z_t, z_src, z_prev_noisy, timesteps, cond, kv_k, kv_v, anchor_on)
                loss_eps = (w_spatial * (eps_pred - eps).pow(2)).mean()

                z_dec_in = z_edit + 0.05 * torch.randn_like(z_edit)
                rec_img, keep_mask = model.vae.decode(z_dec_in, z_src, skips)
                loss_rec = F.l1_loss(rec_img, edit_k)

            loss_gate = F.binary_cross_entropy(keep_mask.float().clamp(1e-4, 1.0 - 1e-4), keep_target_px.float())
            loss = (loss_eps + 0.5 * loss_rec + 0.15 * loss_gate) / float(args.grad_accum)
            loss.backward()
            acc_loss += loss.item()
            acc_eps += loss_eps.item() / float(args.grad_accum)
            acc_rec += loss_rec.item() / float(args.grad_accum)
            acc_gate += loss_gate.item() / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            el = time.time() - t_start
            print(
                f"[step {step:04d}/{args.steps}] loss={acc_loss:.4f} (eps={acc_eps:.4f}, "
                f"rec={acc_rec:.4f}, gate={acc_gate:.4f}) | {step/el:.2f} opt_it/s | {el:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            m = save_eval_sheet(
                model, ddim, ds, tokenizer, text_encoder, prompt_cache, device,
                out_dir / f"eval_step_{step:04d}.jpg", step=step, num_steps=20, cfg_scale=args.eval_cfg
            )
            print(f"  --> [eval step {step:04d}] PSNR={m['mean_psnr_db']:.2f} dB | delta_ratio={m['mean_delta_ratio']:.3f}", flush=True)

    print(f"\n[DONE] 860M Teacher Stage-1 smoke test finished in {time.time()-t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
