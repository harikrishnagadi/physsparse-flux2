"""Stage B: Train Sana-AnchorFlow (593.5M Linear-Attention DiT) Multi-Step Rectified-Flow Video Editing Teacher
on 1x NVIDIA A100-80GB using HiDream-ai/ReCo-Data + pre-cached Gemma-2-2B embeddings + Tiny-DC-AE (32-ch).

Key Scientific Components:
  1. Initialized from Efficient-Large-Model/Sana_600M_512px_diffusers (native flow_prediction in 32-ch DC-AE space!)
  2. 96-ch Channel Concatenation [z_t, z_src, z_prev] (1x sequence length = 144 tokens @ 384px)
  3. O(1) Constant-Memory Linear-Attention Self-Anchoring (2.03 MB across all 28 layers, 30% anchor dropout)
  4. MirageLSD / Lucy 2.0 History Noise Augmentation (sigma_h ~ U(0, 0.20), 20% frame-0 zeroing)
  5. Explicit Contour-Refined Pixel-Bypass Gate fine-tuning inside TinyDCAE (k_t * I_t + (1 - k_t) * Dec(z))
  6. Clean Dual-CFG FlowMatch Euler evaluation on ZERO-LEAKAGE ReCo validation clips + user webcam portrait!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sana_anchorflow import SanaAnchorFlow
from tiny_dcae import TinyDCAE

LATENT_SCALE = 0.41407


class ReCoClipDataset(Dataset):
    def __init__(self, items: list, num_frames: int = 8):
        self.items = items
        self.num_frames = num_frames

    def __len__(self) -> int:
        return len(self.items) * (self.num_frames - 1)

    @staticmethod
    def _load(p: Path, flip: bool) -> torch.Tensor:
        im = Image.open(p).convert("RGB")
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        return torch.from_numpy(np.asarray(im, dtype=np.float32)).permute(2, 0, 1).div(127.5).sub(1.0)

    def __getitem__(self, idx: int):
        c = self.items[idx // (self.num_frames - 1)]
        k = (idx % (self.num_frames - 1)) + 1  # k in 1..7; anchor = frame 0
        prev_k = k - 1
        cdir = Path(c["dir"])
        flip = random.random() < 0.5
        return {
            "src_k": self._load(cdir / f"s_{k}.jpg", flip),
            "edit_k": self._load(cdir / f"e_{k}.jpg", flip),
            "edit_prev": self._load(cdir / f"e_{prev_k}.jpg", flip),
            "edit_anc": self._load(cdir / "e_0.jpg", flip),
            "p_idx": c["p_idx"],
        }


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.998):
    for p_e, p in zip(ema_model.parameters(), model.parameters()):
        p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def sample_sana_euler(
    sana: SanaAnchorFlow,
    vae: TinyDCAE,
    src_k: torch.Tensor,
    edit_prev: torch.Tensor | None,
    edit_anc: torch.Tensor | None,
    cond_emb: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    anchor_on_val: float = 1.0,
    num_steps: int = 16,
    text_cfg: float = 2.5,
    flow_shift: float = 3.0,
    use_pixel_bypass: bool = True,
    seed: int = 42,
):
    """Flow-Matching Euler sampler with shifted sigmas (flow_shift=3.0) and clean Text-Only CFG (no anchor blowout!).
    IMPORTANT: Pass edit_prev=None for Frame-0 (zero-history) so z_prev is exact latent zeros (NOT vae.encode(grey)!).
    """
    device = src_k.device
    B = src_k.shape[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z_src_raw, skips = vae.encode_with_skips(src_k)
        z_src = z_src_raw * LATENT_SCALE
        if edit_prev is None:
            z_prev = torch.zeros_like(z_src)
        else:
            z_prev = vae.encode(edit_prev) * LATENT_SCALE

        if edit_anc is None or anchor_on_val <= 0.0:
            anc_state = torch.zeros((sana.num_layers, B, 36, 33, 32), device=device, dtype=z_src.dtype)
        else:
            z_anc = vae.encode(edit_anc) * LATENT_SCALE
            anc_state = sana.extract_anchor_state(z_anc, cond_emb, cond_mask)
        anc_flag = torch.full((B, 1, 1, 1), anchor_on_val, device=device, dtype=z_src.dtype)

        # Shifted rectified-flow schedule: t_lin in [1 -> 0], t_shifted = shift*t / (1 + (shift-1)*t)
        ts_lin = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        ts = (flow_shift * ts_lin) / (1.0 + (flow_shift - 1.0) * ts_lin)

        gen = torch.Generator("cpu").manual_seed(seed)
        z = torch.randn(z_src.shape, generator=gen, dtype=z_src.dtype).to(device)
        for i in range(num_steps):
            t_cur = ts[i]
            dt = ts[i] - ts[i + 1]
            t_vec = torch.full((B,), float(t_cur.item()), device=device, dtype=z.dtype)
            v_c = sana.predict_velocity(z, z_src, z_prev, t_vec, cond_emb, anc_state, anc_flag, cond_mask)
            if text_cfg > 1.01:
                # Keep anc_flag IDENTICAL in v_u so we ONLY guide text (never over-extrapolate anchor!)
                v_u = sana.predict_velocity(z, z_src, z_prev, t_vec, uncond_emb, anc_state, anc_flag, uncond_mask)
                v = v_u + text_cfg * (v_c - v_u)
            else:
                v = v_c
            z = z - dt * v

        z_out_raw = z / LATENT_SCALE
        if use_pixel_bypass:
            out_m11, keep_mask = vae.decode_edited(z_out_raw, z_src_raw, src_k, skips)
        else:
            out_m11 = vae.decode_pure(z_out_raw)
            keep_mask = torch.zeros((B, 1, src_k.shape[2], src_k.shape[3]), device=device)
    return out_m11.float(), keep_mask.float(), z_out_raw.float()


@torch.no_grad()
def evaluate_stageB(
    sana_ema: SanaAnchorFlow,
    vae: TinyDCAE,
    val_items: list,
    pcache: dict,
    webcam_path: Path | None,
    device: torch.device,
    out_img: Path,
    step: int,
) -> dict:
    sana_ema.eval()
    vae.eval()
    embs_all = pcache["embs"]
    masks_all = pcache["masks"]
    p2idx = pcache["p2idx"]
    u_idx = p2idx[""]
    uncond_emb = embs_all[u_idx : u_idx + 1].to(device)
    uncond_mask = masks_all[u_idx : u_idx + 1].to(device)

    by_cat = {}
    for it in val_items:
        by_cat.setdefault(it["cat"], []).append(it)

    picked = []
    for cat in ("add", "replace", "remove", "style"):
        if cat in by_cat:
            picked.extend(by_cat[cat][:2])

    rows = []
    full_psnrs, bg_psnrs, delta_ratios = [], [], []
    for it in picked:
        cdir = Path(it["dir"])
        k = 4
        s_k = torch.from_numpy(np.asarray(Image.open(cdir / f"s_{k}.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
        e_k = torch.from_numpy(np.asarray(Image.open(cdir / f"e_{k}.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
        e_p = torch.from_numpy(np.asarray(Image.open(cdir / f"e_{k-1}.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
        e_0 = torch.from_numpy(np.asarray(Image.open(cdir / "e_0.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)

        pi = it["p_idx"]
        c_emb = embs_all[pi : pi + 1].to(device)
        c_msk = masks_all[pi : pi + 1].to(device)

        pred_anc, kmask, _ = sample_sana_euler(sana_ema, vae, s_k, e_p, e_0, c_emb, c_msk, uncond_emb, uncond_mask, anchor_on_val=1.0, num_steps=16, text_cfg=2.5)
        pred_txt, _, _ = sample_sana_euler(sana_ema, vae, s_k, None, None, c_emb, c_msk, uncond_emb, uncond_mask, anchor_on_val=0.0, num_steps=16, text_cfg=2.5)

        mse_full = float(F.mse_loss(pred_anc * 0.5 + 0.5, e_k * 0.5 + 0.5))
        psnr_full = 10 * math.log10(1.0 / max(mse_full, 1e-8))
        full_psnrs.append(psnr_full)

        # Unedited BG PSNR on true unedited mask (|e_k - s_k| < 0.05)
        bg = (e_k - s_k).abs().mean(dim=1, keepdim=True) < 0.05
        if bg.sum() > 100 and it["cat"] != "style":
            a = (pred_anc * 0.5 + 0.5).expand_as(s_k)
            b = (s_k * 0.5 + 0.5)
            bg3 = bg.expand_as(s_k)
            mse_bg = float(((a[bg3] - b[bg3]) ** 2).mean())
            bg_p = 10 * math.log10(1.0 / max(mse_bg, 1e-8))
            bg_psnrs.append(bg_p)
        else:
            bg_p = 0.0

        ed_d = float((pred_anc - s_k).abs().mean())
        gt_d = float((e_k - s_k).abs().mean())
        delta_ratios.append(ed_d / max(gt_d, 1e-4))
        rows.append((f"[{it['cat'].upper()}] PSNR={psnr_full:.1f}dB | BG={bg_p:.1f}dB | dRatio={ed_d/max(gt_d,1e-4):.2f} | {it['prompt'][:48]}",
                     [s_k, e_0, pred_anc, pred_txt, e_k]))

    # Also evaluate user's own webcam photo (pure text-only zero-shot edit!)
    if webcam_path and webcam_path.exists():
        w_im = Image.open(webcam_path).convert("RGB").resize((384, 384), Image.LANCZOS)
        xw = torch.from_numpy(np.asarray(w_im, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
        w_outs = [xw]
        for wp in ["put stylish black sunglasses on him", "change his hair to bright vibrant red hair", "change his sweater to a bright blue denim jacket", "Convert the video into a cyberpunk neon anime style"]:
            wi = p2idx.get(wp, u_idx)
            p_out, _, _ = sample_sana_euler(
                sana_ema, vae, xw, None, None,
                embs_all[wi : wi + 1].to(device), masks_all[wi : wi + 1].to(device),
                uncond_emb, uncond_mask, anchor_on_val=0.0, num_steps=16, text_cfg=3.0,
            )
            w_outs.append(p_out)
        rows.append(("USER WEBCAM ZERO-SHOT (Text-Only): Orig | Sunglasses | Red Hair | Blue Jacket | Cyberpunk", w_outs))

    S = 256
    pad = 24
    sheet = Image.new("RGB", (S * 5, (S + pad) * len(rows)), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (hdr, ts) in enumerate(rows):
        y0 = ri * (S + pad)
        draw.text((8, y0 + 5), f"StageB Step {step} | {hdr}", fill=(235, 243, 255))
        for ci, t in enumerate(ts):
            arr = ((t[0].detach().cpu().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(arr).resize((S, S), Image.LANCZOS), (ci * S, y0 + pad))
    sheet.save(out_img, quality=92)
    sana_ema.train()
    vae.train()
    return {
        "mean_full_psnr": round(float(np.mean(full_psnrs)), 2),
        "mean_bg_psnr": round(float(np.mean(bg_psnrs)), 2) if bg_psnrs else 0.0,
        "mean_delta_ratio": round(float(np.mean(delta_ratios)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="/mnt/nvme/reco_data")
    ap.add_argument("--tiny_dcae_ckpt", type=str, default="/mnt/nvme/checkpoints/stageA_tiny_dcae/tiny_dcae_best.pt")
    ap.add_argument("--out_dir", type=str, default="/mnt/nvme/checkpoints/stageB_sana_rf")
    ap.add_argument("--webcam_img", type=str, default="/mnt/nvme/01_portrait_webcam.png")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--resume_ckpt", type=str, default="")
    ap.add_argument("--polish_mode", action="store_true", help="Stage B2: 50/50 Frame-0/Streaming + Unedited Latent Lock + faster EMA")
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.data_root) / "manifest.json").read_text())
    pcache = torch.load(Path(args.data_root) / "prompt_cache_bf16.pt", map_location="cpu", weights_only=False)
    embs_cpu = pcache["embs"]
    masks_cpu = pcache["masks"]
    uncond_idx = pcache["p2idx"][""]

    ds = ReCoClipDataset(manifest["train"])
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)

    print("[Stage B] Loading TinyDCAE + SanaAnchorFlow (593.5M from Sana_600M_512px_diffusers)...", flush=True)
    vae = TinyDCAE().to(device)
    vck = torch.load(args.tiny_dcae_ckpt, map_location="cpu", weights_only=False)
    vae.load_state_dict({k: v.float() for k, v in vck["state_dict"].items()})
    # Freeze TinyDCAE encoder so 32-ch latent space stays 100% locked; fine-tune bypass gate + skip projs!
    for name, p in vae.named_parameters():
        p.requires_grad_(name.startswith(("gate_", "skip_proj_")))

    sana = SanaAnchorFlow.from_pretrained("Efficient-Large-Model/Sana_600M_512px_diffusers").to(device)
    if args.resume_ckpt:
        print(f"[Stage B] Resuming weights from {args.resume_ckpt} (polish_mode={args.polish_mode})...", flush=True)
        rck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        sana.load_state_dict({k: v.float() for k, v in rck["sana_ema_bf16"].items()})
        if "vae_fp16" in rck:
            vae.load_state_dict({k: v.float() for k, v in rck["vae_fp16"].items()})
    # 80GB A100 has plenty of VRAM at 12x12 latent tokens (144 seq len) — skip grad checkpointing for ~35% faster steps!
    sana_ema = copy.deepcopy(sana).eval()
    for p in sana_ema.parameters():
        p.requires_grad_(False)

    trainable = list(sana.parameters()) + [p for p in vae.parameters() if p.requires_grad]
    print(f"[Stage B] Trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M | bs={args.bs} | steps={args.steps}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-2)

    def lr_lambda(s: int) -> float:
        if s < 400:
            return float(s + 1) / 400.0
        prog = (s - 400) / max(args.steps - 400, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1e9
    t0 = time.time()
    step = 0
    it = iter(dl)
    while step < args.steps:
        step += 1
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        src_k = batch["src_k"].to(device, non_blocking=True)
        edit_k = batch["edit_k"].to(device, non_blocking=True)
        edit_prev = batch["edit_prev"].to(device, non_blocking=True)
        edit_anc = batch["edit_anc"].to(device, non_blocking=True)
        p_idxs = batch["p_idx"].clone()
        B = src_k.shape[0]

        # 10% prompt dropout (for Text CFG) + Frame-0 vs Causal Streaming balance
        drop_m = torch.rand(B) < 0.10
        p_idxs[drop_m] = uncond_idx
        cond_emb = embs_cpu[p_idxs].to(device, non_blocking=True)
        cond_mask = masks_cpu[p_idxs].to(device, non_blocking=True)
        if args.polish_mode:
            # Stage B2 Polish: 50% pure Frame-0 (z_prev=0, anchor_on=0) + 50% Causal Streaming (z_prev + O(1) Anchor)!
            is_streaming = (torch.rand(B, 1, 1, 1, device=device) > 0.50).float()
            anchor_on = is_streaming
        else:
            is_streaming = (torch.rand(B, 1, 1, 1, device=device) > 0.20).float()
            anchor_on = (torch.rand(B, 1, 1, 1, device=device) > 0.30).float()

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z_src_raw, skips = vae.encode_with_skips(src_k)
            z_edit_raw = vae.encode(edit_k)
            z_prev_raw = vae.encode(edit_prev)
            z_anc_raw = vae.encode(edit_anc)

            z_src = z_src_raw * LATENT_SCALE
            z_edit = z_edit_raw * LATENT_SCALE
            z_prev = z_prev_raw * LATENT_SCALE
            z_anc = z_anc_raw * LATENT_SCALE

            # MirageLSD / Lucy 2.0 History Noise Augmentation + Frame-0 zeroing
            sigma_h = torch.rand(B, 1, 1, 1, device=device) * 0.20
            z_prev_noisy = ((1.0 - sigma_h) * z_prev + sigma_h * torch.randn_like(z_prev)) * is_streaming

            # O(1) Detached Self-Anchor State from frame 0 E_0 (2.03 MB/sample)
            anc_state = sana.extract_anchor_state(z_anc, cond_emb, cond_mask).detach()

            # Spatial edit-region upweighting (2.5x on changed region) + keep_target for Pixel-Bypass Gate
            diff_px = (edit_k - src_k).abs().mean(dim=1, keepdim=True)
            edit_mask_px = ((diff_px - 0.05) / 0.10).clamp(0.0, 1.0)
            keep_target_px = 1.0 - edit_mask_px
            edit_mask_lat = F.interpolate(edit_mask_px, size=z_edit.shape[-2:], mode="area")
            keep_target_lat = 1.0 - edit_mask_lat
            w_spatial = 1.0 + 2.5 * edit_mask_lat

        # Shifted LogitNormal Rectified-Flow timestep sampling (matches Sana flow_shift=3.0!)
        t_u = torch.sigmoid(torch.randn(B, device=device)).clamp(0.001, 0.999)
        t_cont = (3.0 * t_u) / (1.0 + 2.0 * t_u)
        t_view = t_cont.view(B, 1, 1, 1)
        eps = torch.randn_like(z_edit)
        z_t = (1.0 - t_view) * z_edit + t_view * eps
        v_target = eps - z_edit

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v_pred = sana.predict_velocity(z_t, z_src, z_prev_noisy, t_cont, cond_emb, anc_state, anchor_on, cond_mask)
            loss_rf = (w_spatial * (v_pred - v_target).pow(2)).mean()

            # Direct x_0 unedited-latent lock (forces z_hat_0 == z_src on untouched regions -> snaps Pixel-Bypass Gate to 1.0!)
            if args.polish_mode:
                z_hat_0 = z_t - t_view * v_pred
                loss_lat_bg = ((1.0 - t_view) * keep_target_lat * (z_hat_0 - z_src).abs()).mean()
            else:
                loss_lat_bg = torch.tensor(0.0, device=device)

            # Joint Pixel-Bypass Gate refinement on slightly noisy target latent
            z_dec_in = z_edit_raw + 0.06 * torch.randn_like(z_edit_raw)
            rec_byp, keep_mask = vae.decode_edited(z_dec_in, z_src_raw, src_k, skips)
            loss_byp = F.l1_loss(rec_byp, edit_k)

        loss_gate = F.binary_cross_entropy(keep_mask.float().clamp(1e-4, 1.0 - 1e-4), keep_target_px.float())
        loss = loss_rf + 0.50 * loss_lat_bg + 0.35 * loss_byp + 0.15 * loss_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        ema_decay = 0.994 if args.polish_mode else (0.998 if step > 500 else 0.95)
        update_ema(sana_ema, sana, decay=ema_decay)

        if step == 1 or step % 100 == 0 or step == args.steps:
            el = time.time() - t0
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[StageB {step:05d}/{args.steps}] loss={loss.item():.4f} (rf={loss_rf.item():.4f}, "
                f"byp={loss_byp.item():.4f}, gate={loss_gate.item():.4f}) | "
                f"{step/el:.2f} it/s | {vram_gb:.1f}GB | {el/60:.1f}m",
                flush=True,
            )

        if step == 20 or step % args.eval_every == 0 or step == args.steps:
            ckpt = {
                "step": step,
                "sana_ema_bf16": {k: v.bfloat16().cpu() for k, v in sana_ema.state_dict().items()},
                "vae_fp16": {k: v.half().cpu() for k, v in vae.state_dict().items()},
            }
            torch.save(ckpt, out_dir / "sana_stageB_latest.pt")
            m = evaluate_stageB(
                sana_ema, vae, manifest["val"], pcache, Path(args.webcam_img), device,
                out_dir / f"stageB_eval_{step:05d}.jpg", step=step,
            )
            score = m["mean_full_psnr"] + 0.3 * m["mean_bg_psnr"]
            print(
                f"  --> [StageB eval {step:05d}] full_PSNR={m['mean_full_psnr']}dB | "
                f"BG_PSNR={m['mean_bg_psnr']}dB | dRatio={m['mean_delta_ratio']}",
                flush=True,
            )
            ckpt["metrics"] = m
            torch.save(ckpt, out_dir / "sana_stageB_latest.pt")
            if score > best_score:
                best_score = score
                torch.save(ckpt, out_dir / "sana_stageB_teacher_best.pt")
                print(f"      *** Saved new best sana_stageB_teacher_best.pt (score={score:.2f}) ***", flush=True)

    print(f"[Stage B DONE] Total time: {(time.time()-t0)/60:.1f} min -> {out_dir / 'sana_stageB_teacher_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
