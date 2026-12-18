"""Stage-1 Rectified-Flow Teacher Training for AnchorFlow-ANE (318M Causal Video Editor).

Works identically on:
  - Apple M2 MPS (--smoke_test: 4-clip ReCo-Data proof-of-life verification, $0 cost!)
  - NVIDIA A100/H100 CUDA (BF16 full-scale training on HiDream-ai/ReCo-Data shards)

Mathematical Formulation (Zero Collapse — Noisy Rectified-Flow Velocity Matching):
  z_t = (1 - t) * z_edit + t * eps,    t ~ LogitNormal(0, 1),    v* = eps - z_edit
  L_RF = E[ w_spatial * || v_theta(z_t, z_src, z_prev_noisy, K_anc, V_anc, c, t) - v* ||^2 ]
  L_dec = L1(Decode_skip(z_edit + jitter, z_src, skips), E_k) + 0.5 * BCE_fp32(keep_mask, 1 - edit_mask)

Key Decart / Self-Forcing Mechanisms Built In:
  1. Lucy Edit 1.0 Channel Concat: [z_t, z_src, z_prev] (12 ch, 1x sequence length)
  2. MirageLSD / Lucy 2.0 History Noise Augmentation: z_prev corrupted by sigma_h ~ U(0, 0.20) + 20% zero-drop
  3. Lucy 2.5 Self-Anchoring (Cached 6-layer Reference-KV from frame 0 E_0) + 30% Anchor Dropout
  4. 10% Prompt Dropout for Classifier-Free Guidance (CFG) during Stage-1 Teacher sampling
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from anchorflow_ane import AnchorFlowANE


def load_sbs_mp4_frames(mp4_path: Path, size: int = 384, num_frames: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Read a side-by-side [Src | Edit] MP4 from ReCo-Data -> (src_frames, edit_frames) uint8 [T, H, W, 3]."""
    cmd_p = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(mp4_path),
    ]
    info = json.loads(subprocess.check_output(cmd_p).decode())["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-vframes", str(max(num_frames * 2, 24)), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    total = len(raw) // (w * h * 3)
    arr = np.frombuffer(raw[: total * w * h * 3], dtype=np.uint8).reshape(total, h, w, 3)
    idxs = np.linspace(0, max(total - 1, 0), num_frames).round().astype(int)
    mid = w // 2
    srcs, eds = [], []
    for i in idxs:
        s_im = Image.fromarray(arr[i, :, :mid]).resize((size, size), Image.LANCZOS)
        e_im = Image.fromarray(arr[i, :, mid:]).resize((size, size), Image.LANCZOS)
        srcs.append(np.asarray(s_im, dtype=np.uint8))
        eds.append(np.asarray(e_im, dtype=np.uint8))
    return np.stack(srcs, axis=0), np.stack(eds, axis=0)


class PreloadedReCoClipDataset(Dataset):
    """Fast in-RAM clip dataset for ReCo-Data (side-by-side MP4s or paired dirs)."""

    def __init__(self, clip_specs: List[Tuple[Path, str, str]], size: int = 384, num_frames: int = 8, virtual_len: int = 1000):
        self.clips = []
        self.virtual_len = virtual_len
        for mp4_p, prompt, cat in clip_specs:
            srcs, eds = load_sbs_mp4_frames(mp4_p, size=size, num_frames=num_frames)
            self.clips.append({
                "name": f"{cat}_{mp4_p.stem[:8]}",
                "cat": cat,
                "prompt": prompt,
                "src": srcs,   # [T, H, W, 3] uint8
                "edit": eds,   # [T, H, W, 3] uint8
            })

    def __len__(self) -> int:
        return self.virtual_len

    @staticmethod
    def _to_m11(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr).permute(2, 0, 1).float().div(127.5).sub(1.0)

    def __getitem__(self, idx: int) -> dict:
        c = self.clips[idx % len(self.clips)]
        T = c["src"].shape[0]
        # Frame 0 = anchor (E_0), sample target frame k in [1..T-1] (or [0..T-1])
        k = random.randint(1, T - 1)
        prev_k = max(0, k - 1)
        return {
            "src_k": self._to_m11(c["src"][k]),
            "edit_k": self._to_m11(c["edit"][k]),
            "edit_prev": self._to_m11(c["edit"][prev_k]),
            "edit_anc": self._to_m11(c["edit"][0]),
            "prompt": c["prompt"],
            "is_first": float(k == 0),
        }


@torch.no_grad()
def encode_prompts_cached(prompts: List[str], tokenizer, text_encoder, device: torch.device, cache: dict) -> torch.Tensor:
    out = []
    for p in prompts:
        if p not in cache:
            toks = tokenizer(
                [p], padding="max_length", max_length=tokenizer.model_max_length,
                truncation=True, return_tensors="pt"
            ).input_ids.to(device)
            emb = text_encoder(toks, return_dict=False)[0].detach().cpu()
            cache[p] = emb
        out.append(cache[p])
    return torch.cat(out, dim=0).to(device)


@torch.no_grad()
def sample_rf_euler(
    model: AnchorFlowANE,
    src_k: torch.Tensor,
    edit_prev: torch.Tensor,
    edit_anc: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    anchor_on_val: float = 1.0,
    num_steps: int = 12,
    cfg_scale: float = 2.0,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-step Rectified-Flow Euler sampler (t = 1 -> 0) for Stage-1 Teacher evaluation."""
    device = src_k.device
    B = src_k.shape[0]
    z_src, skips = model.vae.encode(src_k)
    z_prev, _ = model.vae.encode(edit_prev)
    kv_640, kv_1280 = model.extract_anchor_kv(edit_anc, cond)
    anc_flag = torch.full((B, 1, 1, 1), anchor_on_val, device=device, dtype=z_src.dtype)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(z_src.shape, generator=gen, dtype=z_src.dtype).to(device)
    dt = 1.0 / float(num_steps)
    for s in range(num_steps):
        t_val = 1.0 - s * dt
        t_vec = torch.full((B,), t_val, device=device, dtype=z.dtype)
        v_c = model.predict_velocity(z, z_src, z_prev, t_vec, cond, kv_640, kv_1280, anc_flag)
        if cfg_scale > 1.01:
            anc_zero = torch.zeros_like(anc_flag)
            v_u = model.predict_velocity(z, z_src, torch.zeros_like(z_prev), t_vec, uncond, kv_640, kv_1280, anc_zero)
            v = v_u + cfg_scale * (v_c - v_u)
        else:
            v = v_c
        z = z - dt * v
    out_m11, keep_mask = model.vae.decode(z, z_src, skips)
    return out_m11, keep_mask


def save_eval_sheet(
    model: AnchorFlowANE,
    ds: PreloadedReCoClipDataset,
    tokenizer,
    text_encoder,
    prompt_cache: dict,
    device: torch.device,
    out_path: Path,
    step: int,
    num_steps: int = 12,
) -> dict:
    model.eval()
    S = 256
    pad_top = 24
    rows = []
    psnr_list, delta_list = [], []
    uncond = encode_prompts_cached([""], tokenizer, text_encoder, device, prompt_cache)

    for c in ds.clips:
        k = min(4, c["src"].shape[0] - 1)  # middle frame
        src_k = ds._to_m11(c["src"][k]).unsqueeze(0).to(device)
        gt_k = ds._to_m11(c["edit"][k]).unsqueeze(0).to(device)
        prev_k = ds._to_m11(c["edit"][k - 1]).unsqueeze(0).to(device)
        anc_0 = ds._to_m11(c["edit"][0]).unsqueeze(0).to(device)
        cond = encode_prompts_cached([c["prompt"]], tokenizer, text_encoder, device, prompt_cache)

        pred_anc, _ = sample_rf_euler(model, src_k, prev_k, anc_0, cond, uncond, anchor_on_val=1.0, num_steps=num_steps, cfg_scale=2.0)
        pred_noanc, _ = sample_rf_euler(model, src_k, torch.zeros_like(prev_k), anc_0, cond, uncond, anchor_on_val=0.0, num_steps=num_steps, cfg_scale=2.0)

        # Measure full PSNR vs GT + edit-delta magnitude (verify ZERO collapse!)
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
    col_lbls = ["Src (t=mid)", "Anchor E_0", f"Pred+Anchor ({num_steps}s)", f"Pred Text-Only", "Ground Truth"]
    for ri, (name, prompt, psnr, ed, gtd, imgs) in enumerate(rows):
        y0 = ri * (S + pad_top)
        draw.text((8, y0 + 5), f"Step {step} | {name} | PSNR={psnr:.1f}dB | |dPred|={ed:.3f} (GT={gtd:.3f}) | {prompt[:65]}", fill=(235, 243, 255))
        for ci, (arr, lbl) in enumerate(zip(imgs, col_lbls)):
            sheet.paste(Image.fromarray(arr).resize((S, S), Image.LANCZOS), (ci * S, y0 + pad_top))
            draw.rectangle([ci * S, y0 + pad_top, ci * S + 118, y0 + pad_top + 15], fill=(0, 0, 0))
            draw.text((ci * S + 3, y0 + pad_top + 2), lbl, fill=(134, 239, 172))
    sheet.save(out_path, quality=92)
    model.train()
    return {
        "mean_psnr_db": round(float(np.mean(psnr_list)), 2),
        "mean_delta_ratio": round(float(np.mean(delta_list)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke_test", action="store_true", help="Local Apple M2 4-clip ReCo-Data proof-of-life test")
    ap.add_argument("--reco_dir", type=str, default="/Volumes/SSD/cpugen/keyprop-edge/data/open_vedit_sample/reco_examples/examples")
    ap.add_argument("--out_dir", type=str, default="/Volumes/SSD/cpugen/keyprop-edge/results/anchorflow_stage1_smoke")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--eval_every", type=int, default=80)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_bf16 = (device.type == "cuda")
    print(f"[stage1] Device={device} | bf16={use_bf16} | steps={args.steps} | bs={args.bs} | lr={args.lr}", flush=True)

    # Pick 4 crisp diverse clips (1 add, 1 replace, 1 remove, 1 style)
    reco_base = Path(args.reco_dir)
    specs: List[Tuple[Path, str, str]] = []
    picks = [
        ("add", "0a0a01361a4652912b5dd5812f5ab75cddebbcb7b2fa1a0b881a355281a3a3a4.mp4"),     # tabby cat on lap
        ("replace", "0dda122ea5"),                                                              # woman -> white robot
        ("remove", "00ee15d0b6"),                                                               # remove white monument
        ("style", "075c4e93d8"),                                                                # line art talking man
    ]
    for cat, pref in picks:
        matches = sorted((reco_base / cat).glob(f"{pref}*.mp4"))
        if not matches:
            matches = sorted((reco_base / cat).glob("*.mp4"))[:1]
        mp4 = matches[0]
        prompt = mp4.with_suffix(".txt").read_text().strip()
        specs.append((mp4, prompt, cat))
        print(f"  clip [{cat:7s}] {mp4.stem[:10]} -> {prompt[:75]}", flush=True)

    ds = PreloadedReCoClipDataset(specs, size=args.size, num_frames=8, virtual_len=max(args.steps * args.bs * 2, 1000))
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True)

    model, tokenizer, text_encoder = AnchorFlowANE.from_pretrained_sdxs()
    text_encoder = text_encoder.to(device).eval()
    for p in text_encoder.parameters():
        p.requires_grad_(False)
    model = model.to(device)
    model.train()

    # Pre-cache CLIP embeddings for all clip prompts + ""
    prompt_cache: dict = {}
    encode_prompts_cached([""] + [p for _, p, _ in specs], tokenizer, text_encoder, device, prompt_cache)
    # Free text_encoder from GPU/MPS RAM once cached!
    text_encoder.cpu()
    if device.type == "mps":
        torch.mps.empty_cache()

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[stage1] Trainable params: {sum(p.numel() for p in trainable)/1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-2)

    # Baseline eval at step 0
    m0 = save_eval_sheet(model, ds, tokenizer, text_encoder.to(device), prompt_cache, device, out_dir / "eval_step_0000.jpg", step=0)
    text_encoder.cpu()
    print(f"[eval step 0000] PSNR={m0['mean_psnr_db']:.2f} dB | delta_ratio={m0['mean_delta_ratio']:.3f}", flush=True)

    t_start = time.time()
    step = 0
    it = iter(dl)
    while step < args.steps:
        step += 1
        batch = next(it)
        src_k = batch["src_k"].to(device)
        edit_k = batch["edit_k"].to(device)
        edit_prev = batch["edit_prev"].to(device)
        edit_anc = batch["edit_anc"].to(device)
        prompts = list(batch["prompt"])
        B = src_k.shape[0]

        # 10% Prompt Dropout (CFG) + 30% Anchor Dropout (zero-anchor text mode)
        drop_p = [("" if random.random() < 0.10 else p) for p in prompts]
        cond = encode_prompts_cached(drop_p, tokenizer, text_encoder, device, prompt_cache)
        anchor_on = (torch.rand(B, 1, 1, 1, device=device) > 0.30).float()

        with torch.no_grad():
            z_src, skips = model.vae.encode(src_k)
            z_edit, _ = model.vae.encode(edit_k)
            z_prev, _ = model.vae.encode(edit_prev)
            # MirageLSD / Lucy 2.0 History Noise Augmentation + 20% frame-0 zeroing
            sigma_h = torch.rand(B, 1, 1, 1, device=device) * 0.20
            z_prev_noisy = (1.0 - sigma_h) * z_prev + sigma_h * torch.randn_like(z_prev)
            prev_keep = (torch.rand(B, 1, 1, 1, device=device) > 0.20).float()
            z_prev_noisy = z_prev_noisy * prev_keep

            # Extract detached Anchor KV from frame 0 (E_0)
            kv_640, kv_1280 = model.extract_anchor_kv(edit_anc, cond)
            kv_640 = kv_640.detach()
            kv_1280 = kv_1280.detach()

            # Pixel edit mask for spatial upweighting + Gated TAESD-Skip supervision
            diff_px = (edit_k - src_k).abs().mean(dim=1, keepdim=True)  # [B, 1, H, W] in [0, 2]
            edit_mask_px = ((diff_px - 0.06) / 0.12).clamp(0.0, 1.0)
            keep_target_px = 1.0 - edit_mask_px
            edit_mask_lat = F.interpolate(edit_mask_px, size=z_edit.shape[-2:], mode="area")
            w_spatial = 1.0 + 2.5 * edit_mask_lat

        # Logit-Normal Rectified-Flow timestep sampling t in (0, 1)
        t_cont = torch.sigmoid(torch.randn(B, device=device)).clamp(0.001, 0.999)
        t_view = t_cont.view(B, 1, 1, 1)
        eps = torch.randn_like(z_edit)
        z_t = (1.0 - t_view) * z_edit + t_view * eps
        v_target = eps - z_edit

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            v_pred = model.predict_velocity(z_t, z_src, z_prev_noisy, t_cont, cond, kv_640, kv_1280, anchor_on)
            loss_rf = (w_spatial * (v_pred - v_target).pow(2)).mean()

            # Decoder + Gated TAESD-Skip supervision on slightly jittered clean target latent
            z_dec_in = z_edit + 0.05 * torch.randn_like(z_edit)
            rec_img, keep_mask = model.vae.decode(z_dec_in, z_src, skips)
            loss_rec = F.l1_loss(rec_img, edit_k)

        # FP32 BCE outside autocast (prevents BF16 numerical instability!)
        loss_gate = F.binary_cross_entropy(keep_mask.float().clamp(1e-4, 1.0 - 1e-4), keep_target_px.float())
        loss = loss_rf + 0.5 * loss_rec + 0.15 * loss_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 20 == 0 or step == args.steps:
            el = time.time() - t_start
            print(
                f"[step {step:04d}/{args.steps}] loss={loss.item():.4f} (rf={loss_rf.item():.4f}, "
                f"rec={loss_rec.item():.4f}, gate={loss_gate.item():.4f}) | {step/el:.2f} it/s | {el:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            m = save_eval_sheet(model, ds, tokenizer, text_encoder, prompt_cache, device, out_dir / f"eval_step_{step:04d}.jpg", step=step)
            print(f"  --> [eval step {step:04d}] PSNR={m['mean_psnr_db']:.2f} dB | delta_ratio={m['mean_delta_ratio']:.3f} | saved eval_step_{step:04d}.jpg", flush=True)

    print(f"\n[DONE] Stage-1 RF smoke test finished in {time.time()-t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
