"""Stages C & D: 1-to-2 Step DMD2 + PatchGAN Distillation (Stage C) & Self-Forcing 6-Frame AR Rollout (Stage D)
for Sana-AnchorFlow (593.5M Linear-Attention DiT + O(1) 2.03 MB Self-Anchoring + Tiny-DC-AE Pixel-Bypass Gate).

Also runs the complete scientific ablation suite on held-out ReCo-Data validation videos:
  - Stage B (16-step Teacher) vs Stage C (2-step DMD2) vs Stage D (2-step Self-Forcing) vs Stage D (1-step)
  - O(1) Self-Anchoring ON vs OFF
  - Contour-Refined Pixel-Bypass Gate ON vs OFF
  - Real measured GPU latency (ms/frame & FPS)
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
sys.path.insert(0, str(ROOT / "scripts"))
from sana_anchorflow import SanaAnchorFlow
from tiny_dcae import TinyDCAE
from gpu_train_stageA_tiny_dcae import PatchDiscriminator, VGGPerceptualLoss
from gpu_train_stageB_sana_rf import LATENT_SCALE, ReCoClipDataset, sample_sana_euler


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995):
    for p_e, p in zip(ema_model.parameters(), model.parameters()):
        p_e.data.mul_(decay).add_(p.data.to(p_e.dtype), alpha=1.0 - decay)


class ReCoSequenceDataset(Dataset):
    """Returns full L-frame sequences (src_0..L-1, edit_0..L-1) for Stage-D Self-Forcing AR rollouts."""

    def __init__(self, items: list, seq_len: int = 6):
        self.items = items
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _load(p: Path, flip: bool) -> torch.Tensor:
        im = Image.open(p).convert("RGB")
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        return torch.from_numpy(np.asarray(im, dtype=np.float32)).permute(2, 0, 1).div(127.5).sub(1.0)

    def __getitem__(self, idx: int):
        c = self.items[idx]
        cdir = Path(c["dir"])
        flip = random.random() < 0.5
        srcs = torch.stack([self._load(cdir / f"s_{k}.jpg", flip) for k in range(self.seq_len)], dim=0)
        eds = torch.stack([self._load(cdir / f"e_{k}.jpg", flip) for k in range(self.seq_len)], dim=0)
        return {"srcs": srcs, "eds": eds, "p_idx": c["p_idx"]}


def student_fewstep_rollout(
    student: SanaAnchorFlow,
    z_src: torch.Tensor,
    z_prev: torch.Tensor,
    cond_emb: torch.Tensor,
    cond_mask: torch.Tensor,
    anc_state: torch.Tensor,
    anchor_on: torch.Tensor,
    num_steps: int = 2,
    eps_init: torch.Tensor | None = None,
    detach_first_step: bool = False,
) -> torch.Tensor:
    """Differentiable 1-step or 2-step rectified-flow Euler generator G_phi(eps, z_src, z_prev, S_anc, c)."""
    B = z_src.shape[0]
    z = torch.randn_like(z_src) if eps_init is None else eps_init
    if num_steps == 1:
        t1 = torch.ones((B,), device=z.device, dtype=z.dtype)
        v1 = student.predict_velocity(z, z_src, z_prev, t1, cond_emb, anc_state, anchor_on, cond_mask)
        return z - v1
    else:
        # 2-step shifted schedule matching Sana flow_shift=3.0: t=1.0 -> t=0.65 -> t=0.0
        t1 = torch.full((B,), 1.0, device=z.device, dtype=z.dtype)
        t2 = torch.full((B,), 0.65, device=z.device, dtype=z.dtype)
        if detach_first_step:
            with torch.no_grad():
                v1 = student.predict_velocity(z, z_src, z_prev, t1, cond_emb, anc_state, anchor_on, cond_mask)
                z_mid = (z - 0.35 * v1).detach()
        else:
            v1 = student.predict_velocity(z, z_src, z_prev, t1, cond_emb, anc_state, anchor_on, cond_mask)
            z_mid = z - 0.35 * v1
        v2 = student.predict_velocity(z_mid, z_src, z_prev, t2, cond_emb, anc_state, anchor_on, cond_mask)
        return z_mid - 0.65 * v2


def compute_dmd2_loss(
    z_gen: torch.Tensor,
    z_src: torch.Tensor,
    z_prev: torch.Tensor,
    cond_emb: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    anc_state_real: torch.Tensor,
    anc_state_fake: torch.Tensor,
    anchor_on: torch.Tensor,
    real_teacher: SanaAnchorFlow,
    fake_critic: SanaAnchorFlow,
    cfg_scale: float = 2.5,
) -> torch.Tensor:
    """Exact Rectified-Flow Distribution Matching Distillation (DMD2) gradient loss:
        z_t = (1-t) * z_gen + t * eps
        grad_z ~ (v_fake(z_t) - v_real_cfg(z_t)) / (|v_fake - v_real_cfg|.mean() + eps)
    """
    B = z_gen.shape[0]
    with torch.no_grad():
        t_u = torch.rand(B, device=z_gen.device) * 0.90 + 0.05  # t in [0.05, 0.95]
        t_cont = (3.0 * t_u) / (1.0 + 2.0 * t_u)
        t_view = t_cont.view(B, 1, 1, 1)
        eps = torch.randn_like(z_gen)
        z_t = (1.0 - t_view) * z_gen.detach() + t_view * eps

        v_r_c = real_teacher.predict_velocity(z_t, z_src, z_prev, t_cont, cond_emb, anc_state_real, anchor_on, cond_mask)
        v_r_u = real_teacher.predict_velocity(z_t, z_src, z_prev, t_cont, uncond_emb, anc_state_real, anchor_on, uncond_mask)
        v_real = v_r_u + cfg_scale * (v_r_c - v_r_u)

        v_fake = fake_critic.predict_velocity(z_t, z_src, z_prev, t_cont, cond_emb, anc_state_fake, anchor_on, cond_mask)
        # Exact Rectified-Flow DMD2 sign verification:
        #   z_t = (1-t)*x + t*eps, v = eps - x  =>  x_hat = z_t - t*v
        #   x_hat_fake - x_hat_real = (z_t - t*v_fake) - (z_t - t*v_real) = t * (v_real - v_fake)
        #   target = z_gen - grad = z_gen + (x_hat_real - x_hat_fake)  ==>  pushes z_gen TOWARD x_hat_real!
        grad = (v_real - v_fake) * t_view
        norm_factor = grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp(min=0.10)
        grad = (grad / norm_factor).clamp(-2.5, 2.5)
        target = (z_gen - 0.5 * grad).detach()

    return 0.5 * F.mse_loss(z_gen.float(), target.float())


@torch.no_grad()
def run_full_ablation_and_eval(
    student_ema: SanaAnchorFlow,
    teacher: SanaAnchorFlow,
    vae: TinyDCAE,
    val_items: list,
    pcache: dict,
    webcam_path: Path | None,
    device: torch.device,
    out_dir: Path,
    tag: str,
) -> dict:
    student_ema.eval()
    teacher.eval()
    vae.eval()
    embs_all = pcache["embs"]
    masks_all = pcache["masks"]
    p2idx = pcache["p2idx"]
    u_idx = p2idx[""]
    uncond_emb = embs_all[u_idx : u_idx + 1].to(device)
    uncond_mask = masks_all[u_idx : u_idx + 1].to(device)

    # Select 24 balanced held-out validation clips (6 per category)
    by_cat = {}
    for it in val_items:
        by_cat.setdefault(it["cat"], []).append(it)
    eval_clips = []
    for cat in ("add", "replace", "remove", "style"):
        eval_clips.extend(by_cat.get(cat, [])[:6])

    configs = [
        ("StageB_16step_Teacher", "teacher", 16, 1.0, True),
        ("Student_2step_Full", "student", 2, 1.0, True),
        ("Student_1step_Full", "student", 1, 1.0, True),
        ("Ablation_NoAnchor_2step", "student", 2, 0.0, True),
        ("Ablation_NoBypass_2step", "student", 2, 1.0, False),
    ]
    summary = {}
    visual_rows = []

    for cname, which, n_steps, anc_val, use_byp in configs:
        psnrs, bg_psnrs, temp_errs = [], [], []
        for ci, it in enumerate(eval_clips):
            cdir = Path(it["dir"])
            pi = it["p_idx"]
            c_emb = embs_all[pi : pi + 1].to(device)
            c_msk = masks_all[pi : pi + 1].to(device)

            e_0 = torch.from_numpy(np.asarray(Image.open(cdir / "e_0.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
            model_ref = teacher if which == "teacher" else student_ema
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prev_z_scaled = vae.encode(e_0) * LATENT_SCALE
                anc_state = model_ref.extract_anchor_state(prev_z_scaled, c_emb, c_msk)
            anc_flag = torch.full((1, 1, 1, 1), anc_val, device=device, dtype=torch.bfloat16)

            prev_pred_img = None
            prev_gt_img = None
            rollout_imgs = []
            for k in range(1, 6):
                s_k = torch.from_numpy(np.asarray(Image.open(cdir / f"s_{k}.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
                e_k = torch.from_numpy(np.asarray(Image.open(cdir / f"e_{k}.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)

                if which == "teacher":
                    e_prev_gt = torch.from_numpy(np.asarray(Image.open(cdir / f"e_{k-1}.jpg").convert("RGB"), dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
                    pred, _, z_out_raw = sample_sana_euler(teacher, vae, s_k, e_prev_gt, e_0, c_emb, c_msk, uncond_emb, uncond_mask, anchor_on_val=anc_val, num_steps=16, text_cfg=2.5, use_pixel_bypass=use_byp)
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z_src_raw, skips = vae.encode_with_skips(s_k)
                        z_src = z_src_raw * LATENT_SCALE
                        gen = torch.Generator("cpu").manual_seed(42 + k)
                        eps_k = torch.randn(z_src.shape, generator=gen, dtype=z_src.dtype).to(device)
                        z_gen = student_fewstep_rollout(student_ema, z_src, prev_z_scaled, c_emb, c_msk, anc_state, anc_flag, num_steps=n_steps, eps_init=eps_k)
                        prev_z_scaled = z_gen.detach()  # True autoregressive rollout!
                        z_out_raw = z_gen / LATENT_SCALE
                        if use_byp:
                            pred, _ = vae.decode_edited(z_out_raw, z_src_raw, s_k, skips)
                        else:
                            pred = vae.decode_pure(z_out_raw)
                    pred = pred.float()

                mse = float(F.mse_loss(pred * 0.5 + 0.5, e_k * 0.5 + 0.5))
                psnrs.append(10 * math.log10(1.0 / max(mse, 1e-8)))

                bg = (e_k - s_k).abs().mean(dim=1, keepdim=True) < 0.05
                if bg.sum() > 100 and it["cat"] != "style":
                    bg3 = bg.expand_as(s_k)
                    mse_bg = float((((pred * 0.5 + 0.5)[bg3] - (s_k * 0.5 + 0.5)[bg3]) ** 2).mean())
                    bg_psnrs.append(10 * math.log10(1.0 / max(mse_bg, 1e-8)))

                if prev_pred_img is not None:
                    temp_errs.append(float(F.l1_loss(pred - prev_pred_img, e_k - prev_gt_img)))
                prev_pred_img = pred
                prev_gt_img = e_k
                if ci < 4 and cname == "Student_2step_Full":
                    rollout_imgs.append((s_k, pred, e_k))

            if ci < 4 and cname == "Student_2step_Full":
                visual_rows.append((it, e_0, rollout_imgs))

        summary[cname] = {
            "full_psnr_db": round(float(np.mean(psnrs)), 2),
            "unedited_bg_psnr_db": round(float(np.mean(bg_psnrs)), 2) if bg_psnrs else 0.0,
            "temporal_l1_err": round(float(np.mean(temp_errs)), 4) if temp_errs else 0.0,
        }
        print(f"  [{tag} | {cname:24s}] Full={summary[cname]['full_psnr_db']:.2f}dB | BG={summary[cname]['unedited_bg_psnr_db']:.2f}dB | TempErr={summary[cname]['temporal_l1_err']:.4f}", flush=True)

    # Measure real NVIDIA GPU FPS (1-step & 2-step E2E)
    dummy_img = torch.randn(1, 3, 384, 384, device=device)
    dummy_c = embs_all[:1].to(device)
    dummy_m = masks_all[:1].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z_s0 = vae.encode(dummy_img) * LATENT_SCALE
        anc_s = student_ema.extract_anchor_state(z_s0, dummy_c, dummy_m)
        anc_f = torch.ones((1, 1, 1, 1), device=device, dtype=torch.bfloat16)
        for ns in (1, 2):
            for _ in range(10):
                z_sr, sk = vae.encode_with_skips(dummy_img)
                zg = student_fewstep_rollout(student_ema, z_sr * LATENT_SCALE, z_s0, dummy_c, dummy_m, anc_s, anc_f, num_steps=ns)
                _ = vae.decode_edited(zg / LATENT_SCALE, z_sr, dummy_img, sk)
            torch.cuda.synchronize()
            t_b = time.perf_counter()
            for _ in range(50):
                z_sr, sk = vae.encode_with_skips(dummy_img)
                zg = student_fewstep_rollout(student_ema, z_sr * LATENT_SCALE, z_s0, dummy_c, dummy_m, anc_s, anc_f, num_steps=ns)
                _ = vae.decode_edited(zg / LATENT_SCALE, z_sr, dummy_img, sk)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t_b) * 1000.0 / 50.0
            summary[f"gpu_e2e_{ns}step_ms"] = round(ms, 2)
            summary[f"gpu_e2e_{ns}step_fps"] = round(1000.0 / ms, 1)
            print(f"  [GPU Latency {ns}-step E2E @ 384px]: {ms:.2f} ms ({1000.0/ms:.1f} FPS!)", flush=True)

    # Save 6-column AR rollout visual proof sheet (+ user webcam zero-shot 2-step & 1-step!)
    webcam_rows = []
    if webcam_path and webcam_path.exists():
        w_im = Image.open(webcam_path).convert("RGB").resize((384, 384), Image.LANCZOS)
        xw = torch.from_numpy(np.asarray(w_im, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).div(127.5).sub(1.0).to(device)
        for ns in (2, 1):
            w_tiles = [xw]
            w_lbls = ["Orig Webcam"]
            for wp, short_lb in [
                ("put stylish black sunglasses on him", f"{ns}s Sunglasses"),
                ("change his hair to bright vibrant red hair", f"{ns}s Red Hair"),
                ("change his sweater to a bright blue denim jacket", f"{ns}s Blue Jacket"),
                ("Convert the video into a cyberpunk neon anime style", f"{ns}s Cyberpunk"),
                ("make his hair silver", f"{ns}s Silver Hair"),
            ]:
                wi = p2idx.get(wp, u_idx)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z_sr, sk = vae.encode_with_skips(xw)
                    z_src = z_sr * LATENT_SCALE
                    anc_dummy = torch.zeros((28, 1, 36, 33, 32), device=device, dtype=torch.bfloat16)
                    anc_f0 = torch.zeros((1, 1, 1, 1), device=device, dtype=torch.bfloat16)
                    gen = torch.Generator("cpu").manual_seed(42)
                    eps0 = torch.randn(z_src.shape, generator=gen, dtype=z_src.dtype).to(device)
                    zg = student_fewstep_rollout(
                        student_ema, z_src, torch.zeros_like(z_src),
                        embs_all[wi : wi + 1].to(device), masks_all[wi : wi + 1].to(device),
                        anc_dummy, anc_f0, num_steps=ns, eps_init=eps0,
                    )
                    p_out, _ = vae.decode_edited(zg / LATENT_SCALE, z_sr, xw, sk)
                w_tiles.append(p_out.float())
                w_lbls.append(short_lb)
            webcam_rows.append((f"{tag} USER WEBCAM ZERO-SHOT ({ns}-Step Student, Real-Time!)", w_tiles, w_lbls))

    S = 224
    pad = 24
    n_total_rows = len(visual_rows) + len(webcam_rows)
    sheet = Image.new("RGB", (S * 6, (S + pad) * n_total_rows), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (it, e_0, r_imgs) in enumerate(visual_rows):
        y0 = ri * (S + pad)
        draw.text((8, y0 + 5), f"{tag} 2-Step AR Rollout | [{it['cat'].upper()}] {it['prompt'][:75]}", fill=(235, 243, 255))
        tiles = [e_0, r_imgs[0][1], r_imgs[1][1], r_imgs[2][1], r_imgs[4][1], r_imgs[4][2]]
        lbls = ["Anchor E_0", "Pred f1", "Pred f2", "Pred f3", "Pred f5", "GT f5"]
        for ci, (t, lb) in enumerate(zip(tiles, lbls)):
            arr = ((t[0].detach().cpu().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(arr).resize((S, S), Image.LANCZOS), (ci * S, y0 + pad))
            draw.rectangle([ci * S, y0 + pad, ci * S + 92, y0 + pad + 15], fill=(0, 0, 0))
            draw.text((ci * S + 3, y0 + pad + 2), lb, fill=(134, 239, 172))
    for wi_r, (hdr, tiles, lbls) in enumerate(webcam_rows):
        y0 = (len(visual_rows) + wi_r) * (S + pad)
        draw.text((8, y0 + 5), hdr, fill=(250, 204, 21))
        for ci, (t, lb) in enumerate(zip(tiles, lbls)):
            arr = ((t[0].detach().cpu().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(arr).resize((S, S), Image.LANCZOS), (ci * S, y0 + pad))
            draw.rectangle([ci * S, y0 + pad, ci * S + 98, y0 + pad + 15], fill=(0, 0, 0))
            draw.text((ci * S + 3, y0 + pad + 2), lb, fill=(250, 204, 21))
    sheet.save(out_dir / f"{tag}_rollout_eval.jpg", quality=92)
    (out_dir / f"{tag}_metrics.json").write_text(json.dumps(summary, indent=2))
    student_ema.train()
    vae.train()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="/mnt/nvme/reco_data")
    ap.add_argument("--stageB_ckpt", type=str, default="/mnt/nvme/checkpoints/stageB_sana_rf/sana_stageB_teacher_best.pt")
    ap.add_argument("--resume_stageC_ckpt", type=str, default="", help="Load student/vae from Stage C checkpoint and jump straight to Stage D")
    ap.add_argument("--out_dir", type=str, default="/mnt/nvme/checkpoints/stageCD_sana_distill")
    ap.add_argument("--webcam_img", type=str, default="/mnt/nvme/01_portrait_webcam.png")
    ap.add_argument("--stageC_steps", type=int, default=3500)
    ap.add_argument("--stageD_steps", type=int, default=1200)
    ap.add_argument("--bs_c", type=int, default=24)
    ap.add_argument("--bs_d", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.data_root) / "manifest.json").read_text())
    pcache = torch.load(Path(args.data_root) / "prompt_cache_bf16.pt", map_location="cpu", weights_only=False)
    embs_cpu, masks_cpu = pcache["embs"], pcache["masks"]
    uncond_idx = pcache["p2idx"][""]

    print("[Stage C/D] Loading Stage-B EMA Teacher + TinyDCAE...", flush=True)
    ck = torch.load(args.stageB_ckpt, map_location="cpu", weights_only=False)
    vae = TinyDCAE().to(device)
    vae.load_state_dict({k: v.float() for k, v in ck["vae_fp16"].items()})
    for name, p in vae.named_parameters():
        p.requires_grad_(name.startswith(("gate_", "skip_proj_")))

    real_teacher = SanaAnchorFlow.from_pretrained("Efficient-Large-Model/Sana_600M_512px_diffusers").to(device)
    real_teacher.load_state_dict({k: v.float() for k, v in ck["sana_ema_bf16"].items()})
    real_teacher.eval()
    for p in real_teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(real_teacher).train()
    if args.resume_stageC_ckpt:
        print(f"[Stage D] Loading Stage-C distilled student & VAE from {args.resume_stageC_ckpt}...", flush=True)
        ck_c = torch.load(args.resume_stageC_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict({k: v.float() for k, v in ck_c["sana_ema_bf16"].items()})
        vae.load_state_dict({k: v.float() for k, v in ck_c["vae_fp16"].items()})
        for name, p in vae.named_parameters():
            p.requires_grad_(name.startswith(("gate_", "skip_proj_")))
    for p in student.parameters():
        p.requires_grad_(True)
    if args.stageC_steps > 0:
        student.dit.enable_gradient_checkpointing()
    student_ema = copy.deepcopy(student).eval()
    for p in student_ema.parameters():
        p.requires_grad_(False)

    fake_critic = copy.deepcopy(student).train()
    for p in fake_critic.parameters():
        p.requires_grad_(True)
    if args.stageC_steps > 0:
        fake_critic.dit.enable_gradient_checkpointing()

    # Freeze ONLY real_teacher in BF16 (never updated); KEEP student_ema in FP32 to prevent BF16 EMA underflow!
    real_teacher.to(dtype=torch.bfloat16)

    disc = PatchDiscriminator().to(device)
    vgg = VGGPerceptualLoss().to(device).eval()

    opt_g = torch.optim.AdamW(list(student.parameters()) + [p for p in vae.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-2)
    opt_c = torch.optim.AdamW(fake_critic.parameters(), lr=args.lr * 2.0, betas=(0.9, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 2.0, betas=(0.5, 0.999))

    # ==================== STAGE C: 1-to-2 Step DMD2 + PatchGAN ====================
    print(f"\n=== STAGE C: 2-Step & 1-Step DMD2 + PatchGAN Distillation ({args.stageC_steps} steps, bs={args.bs_c}) ===", flush=True)
    ds_c = ReCoClipDataset(manifest["train"])
    dl_c = DataLoader(ds_c, batch_size=args.bs_c, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    it_c = iter(dl_c)
    t0 = time.time()

    for step in range(1, args.stageC_steps + 1):
        try:
            batch = next(it_c)
        except StopIteration:
            it_c = iter(dl_c)
            batch = next(it_c)

        src_k = batch["src_k"].to(device, non_blocking=True)
        edit_k = batch["edit_k"].to(device, non_blocking=True)
        edit_prev = batch["edit_prev"].to(device, non_blocking=True)
        edit_anc = batch["edit_anc"].to(device, non_blocking=True)
        p_idxs = batch["p_idx"]
        B = src_k.shape[0]

        cond_emb = embs_cpu[p_idxs].to(device, non_blocking=True)
        cond_mask = masks_cpu[p_idxs].to(device, non_blocking=True)
        uncond_emb = embs_cpu[uncond_idx : uncond_idx + 1].expand(B, -1, -1).to(device, non_blocking=True)
        uncond_mask = masks_cpu[uncond_idx : uncond_idx + 1].expand(B, -1).to(device, non_blocking=True)
        # 40% pure Frame-0 (z_prev=0, anchor=0) + 60% Causal Streaming (z_prev + O(1) Anchor)
        is_streaming = (torch.rand(B, 1, 1, 1, device=device) > 0.40).float()
        anchor_on = is_streaming

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z_src_raw, skips = vae.encode_with_skips(src_k)
            z_edit_raw = vae.encode(edit_k)
            z_prev_raw = vae.encode(edit_prev)
            z_anc_raw = vae.encode(edit_anc)
            z_src = z_src_raw * LATENT_SCALE
            z_edit = z_edit_raw * LATENT_SCALE
            z_prev = z_prev_raw * LATENT_SCALE
            z_anc = z_anc_raw * LATENT_SCALE

            sigma_h = torch.rand(B, 1, 1, 1, device=device) * 0.20
            z_prev_noisy = ((1.0 - sigma_h) * z_prev + sigma_h * torch.randn_like(z_prev)) * is_streaming

            anc_stu = student.extract_anchor_state(z_anc, cond_emb, cond_mask).detach()
            anc_real = real_teacher.extract_anchor_state(z_anc, cond_emb, cond_mask).detach()
            anc_fake = fake_critic.extract_anchor_state(z_anc, cond_emb, cond_mask).detach()

            diff_px = (edit_k - src_k).abs().mean(dim=1, keepdim=True)
            edit_mask_px = ((diff_px - 0.05) / 0.10).clamp(0.0, 1.0)
            keep_target = 1.0 - edit_mask_px
            edit_mask_lat = F.interpolate(edit_mask_px, size=z_edit.shape[-2:], mode="area")
            w_lat = 1.0 + 3.0 * edit_mask_lat
            w_px = 1.0 + 4.0 * edit_mask_px

        n_steps = 1 if random.random() < 0.30 else 2

        # 1. Update Fake-Score Critic & PatchGAN Discriminator on Student Outputs
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z_gen_det = student_fewstep_rollout(student, z_src, z_prev_noisy, cond_emb, cond_mask, anc_stu, anchor_on, num_steps=n_steps)
            img_gen_det, _ = vae.decode_edited(z_gen_det / LATENT_SCALE, z_src_raw, src_k, skips)

        opt_c.zero_grad(set_to_none=True)
        t_u = torch.sigmoid(torch.randn(B, device=device)).clamp(0.001, 0.999)
        t_c = (3.0 * t_u) / (1.0 + 2.0 * t_u)
        eps_c = torch.randn_like(z_gen_det)
        z_t_c = (1.0 - t_c.view(B, 1, 1, 1)) * z_gen_det + t_c.view(B, 1, 1, 1) * eps_c
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v_f = fake_critic.predict_velocity(z_t_c, z_src, z_prev_noisy, t_c, cond_emb, anc_fake, anchor_on, cond_mask)
            loss_critic = F.mse_loss(v_f, eps_c - z_gen_det)
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(fake_critic.parameters(), 1.0)
        opt_c.step()

        opt_d.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_d = (F.relu(1.0 - disc(edit_k)).mean() + F.relu(1.0 + disc(img_gen_det.detach())).mean()) * 0.5
        loss_d.backward()
        opt_d.step()

        # 2. Update Student Generator (True-Sign DMD2 + Edit-Weighted Latent Anchor + VGG + PatchGAN + BG Lock)
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_gen = student_fewstep_rollout(student, z_src, z_prev_noisy, cond_emb, cond_mask, anc_stu, anchor_on, num_steps=n_steps, detach_first_step=False)
            loss_dmd = compute_dmd2_loss(
                z_gen, z_src, z_prev_noisy, cond_emb, cond_mask, uncond_emb, uncond_mask,
                anc_real, anc_fake, anchor_on, real_teacher, fake_critic, cfg_scale=2.5,
            )
            # Direct edit-weighted latent regression anchor (prevents mode collapse/explosion & focuses on edited region!)
            loss_lat = (w_lat * (z_gen - z_edit).pow(2)).mean()
            img_gen, keep_mask = vae.decode_edited(z_gen / LATENT_SCALE, z_src_raw, src_k, skips)
            loss_pair = 0.35 * (w_px * (img_gen - edit_k).abs()).mean() + 0.18 * vgg(img_gen, edit_k)
            loss_bg = (keep_target * (img_gen - src_k).abs()).mean()
            loss_gan = -disc(img_gen).mean() * 0.04

        loss_gate = F.binary_cross_entropy(keep_mask.float().clamp(1e-4, 1.0 - 1e-4), keep_target.float())
        loss_g = 0.60 * loss_dmd + 0.60 * loss_lat + loss_pair + 0.40 * loss_bg + 0.20 * loss_gate + loss_gan
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_g.step()
        update_ema(student_ema, student, decay=0.992 if step > 100 else 0.90)

        if step == 1 or step % 100 == 0 or step == args.stageC_steps:
            el = time.time() - t0
            print(
                f"[StageC {step:04d}/{args.stageC_steps}] g={loss_g.item():.4f} (dmd={loss_dmd.item():.4f}, "
                f"lat={loss_lat.item():.4f}, pair={loss_pair.item():.4f}, bg={loss_bg.item():.4f}, crit={loss_critic.item():.4f}) | "
                f"{step/el:.2f} it/s | {el/60:.1f}m",
                flush=True,
            )

        if step % 500 == 0:
            torch.save({
                "step": step,
                "sana_ema_bf16": {k: v.bfloat16().cpu() for k, v in student_ema.state_dict().items()},
                "vae_fp16": {k: v.half().cpu() for k, v in vae.state_dict().items()},
            }, out_dir / "sana_stageC_dmd2_best.pt")
        if step == 400 or step == args.stageC_steps:
            torch.save({
                "step": step,
                "sana_ema_bf16": {k: v.bfloat16().cpu() for k, v in student_ema.state_dict().items()},
                "vae_fp16": {k: v.half().cpu() for k, v in vae.state_dict().items()},
            }, out_dir / "sana_stageC_dmd2_best.pt")
            run_full_ablation_and_eval(student_ema, real_teacher, vae, manifest["val"], pcache, Path(args.webcam_img), device, out_dir, f"stageC_{step:04d}")

    # ==================== STAGE D: SELF-FORCING 6-FRAME AR ROLLOUT ====================
    print(f"\n=== STAGE D: Self-Forcing 6-Frame AR Rollout + Self-Anchoring ({args.stageD_steps} steps, bs={args.bs_d}) ===", flush=True)
    # Disable gradient checkpointing for Stage D (bs_d=4 easily fits in 40GB and avoids AR checkpoint mismatch!)
    student.dit.disable_gradient_checkpointing()
    fake_critic.dit.disable_gradient_checkpointing()
    ds_d = ReCoSequenceDataset(manifest["train"], seq_len=6)
    dl_d = DataLoader(ds_d, batch_size=args.bs_d, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    it_d = iter(dl_d)
    for g in opt_g.param_groups:
        g["lr"] = args.lr * 0.6
    t_d = time.time()

    for step in range(1, args.stageD_steps + 1):
        try:
            batch = next(it_d)
        except StopIteration:
            it_d = iter(dl_d)
            batch = next(it_d)

        srcs = batch["srcs"].to(device, non_blocking=True)  # [B, 6, 3, H, W]
        eds = batch["eds"].to(device, non_blocking=True)
        p_idxs = batch["p_idx"]
        B, L = srcs.shape[:2]

        cond_emb = embs_cpu[p_idxs].to(device, non_blocking=True)
        cond_mask = masks_cpu[p_idxs].to(device, non_blocking=True)
        uncond_emb = embs_cpu[uncond_idx : uncond_idx + 1].expand(B, -1, -1).to(device, non_blocking=True)
        uncond_mask = masks_cpu[uncond_idx : uncond_idx + 1].expand(B, -1).to(device, non_blocking=True)

        # Frame 0: 50% Student's OWN generated E_0 (Lucy 2.5 Self-Anchoring!), 50% GT E_0 (Teacher-Anchored!)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z_e0_gt = vae.encode(eds[:, 0]) * LATENT_SCALE
            if random.random() < 0.50:
                z_s0_raw, sk0 = vae.encode_with_skips(srcs[:, 0])
                z_s0 = z_s0_raw * LATENT_SCALE
                anc_dummy = torch.zeros((28, B, 36, 33, 32), device=device, dtype=torch.bfloat16)
                z_e0 = student_fewstep_rollout(student, z_s0, torch.zeros_like(z_s0), cond_emb, cond_mask, anc_dummy, torch.zeros((B, 1, 1, 1), device=device), num_steps=2)
                prev_img_ar, _ = vae.decode_edited(z_e0 / LATENT_SCALE, z_s0_raw, srcs[:, 0], sk0)
                prev_img_ar = prev_img_ar.detach()
            else:
                z_e0 = z_e0_gt
                prev_img_ar = eds[:, 0]
            anc_stu = student.extract_anchor_state(z_e0, cond_emb, cond_mask).detach()
            anc_real = real_teacher.extract_anchor_state(z_e0_gt, cond_emb, cond_mask).detach()
            anc_fake = fake_critic.extract_anchor_state(z_e0, cond_emb, cond_mask).detach()

        anc_flag = torch.ones((B, 1, 1, 1), device=device)
        z_prev_ar = z_e0.detach()

        opt_g.zero_grad(set_to_none=True)
        total_sf_loss = 0.0
        last_z_gen_det = None
        last_z_src = None
        last_z_prev = None
        for k in range(1, L):
            src_k = srcs[:, k]
            ed_k = eds[:, k]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z_src_raw, skips = vae.encode_with_skips(src_k)
                z_src = z_src_raw * LATENT_SCALE
                z_ed_k = vae.encode(ed_k) * LATENT_SCALE
                diff_px = (ed_k - src_k).abs().mean(dim=1, keepdim=True)
                edit_mask_px = ((diff_px - 0.05) / 0.10).clamp(0.0, 1.0)
                keep_target = 1.0 - edit_mask_px
                edit_mask_lat = F.interpolate(edit_mask_px, size=z_src.shape[-2:], mode="area")
                w_lat = 1.0 + 3.0 * edit_mask_lat
                w_px = 1.0 + 4.0 * edit_mask_px

            # Stochastic gradient truncation (Self Forcing): backprop through final denoising step of each frame!
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_gen = student_fewstep_rollout(
                    student, z_src, z_prev_ar, cond_emb, cond_mask, anc_stu, anc_flag,
                    num_steps=2, detach_first_step=True,
                )
                l_dmd = compute_dmd2_loss(
                    z_gen, z_src, z_prev_ar, cond_emb, cond_mask, uncond_emb, uncond_mask,
                    anc_real, anc_fake, anc_flag, real_teacher, fake_critic, cfg_scale=2.5,
                )
                l_lat = (w_lat * (z_gen - z_ed_k).pow(2)).mean()
                img_gen, keep_mask = vae.decode_edited(z_gen / LATENT_SCALE, z_src_raw, src_k, skips)
                l_temp = F.l1_loss(img_gen - prev_img_ar.detach(), ed_k - eds[:, k - 1])
                l_pair = 0.35 * (w_px * (img_gen - ed_k).abs()).mean() + 0.14 * vgg(img_gen, ed_k)
                l_bg = (keep_target * (img_gen - src_k).abs()).mean()
                l_gan_sf = -disc(img_gen).mean() * 0.03

            l_gate = F.binary_cross_entropy(keep_mask.float().clamp(1e-4, 1.0 - 1e-4), keep_target.float())
            step_loss = (0.50 * l_dmd + 0.50 * l_lat + l_pair + 0.50 * l_temp + 0.40 * l_bg + 0.20 * l_gate + l_gan_sf) / float(L - 1)
            step_loss.backward()
            total_sf_loss += step_loss.item()

            # Feed Student's OWN output into next frame!
            last_z_prev = z_prev_ar
            last_z_src = z_src
            last_z_gen_det = z_gen.detach()
            z_prev_ar = last_z_gen_det
            prev_img_ar = img_gen.detach()

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_g.step()
        update_ema(student_ema, student, decay=0.995)

        # Keep fake-score critic synced to the Self-Forcing rollout distribution!
        if last_z_gen_det is not None:
            opt_c.zero_grad(set_to_none=True)
            t_u = torch.sigmoid(torch.randn(B, device=device)).clamp(0.001, 0.999)
            t_c = (3.0 * t_u) / (1.0 + 2.0 * t_u)
            eps_c = torch.randn_like(last_z_gen_det)
            z_t_c = (1.0 - t_c.view(B, 1, 1, 1)) * last_z_gen_det + t_c.view(B, 1, 1, 1) * eps_c
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v_f = fake_critic.predict_velocity(z_t_c, last_z_src, last_z_prev, t_c, cond_emb, anc_fake, anc_flag, cond_mask)
                loss_c_sf = F.mse_loss(v_f, eps_c - last_z_gen_det)
            loss_c_sf.backward()
            torch.nn.utils.clip_grad_norm_(fake_critic.parameters(), 1.0)
            opt_c.step()

        if step == 1 or step % 100 == 0 or step == args.stageD_steps:
            el = time.time() - t_d
            print(f"[StageD-SF {step:04d}/{args.stageD_steps}] sf_loss={total_sf_loss:.4f} | {step/el:.2f} it/s | {el/60:.1f}m", flush=True)
        if step % 300 == 0:
            torch.save({
                "step": step,
                "sana_ema_bf16": {k: v.bfloat16().cpu() for k, v in student_ema.state_dict().items()},
                "vae_fp16": {k: v.half().cpu() for k, v in vae.state_dict().items()},
            }, out_dir / "sana_stageD_selfforcing_best.pt")

    torch.save({
        "step": args.stageD_steps,
        "sana_ema_bf16": {k: v.bfloat16().cpu() for k, v in student_ema.state_dict().items()},
        "vae_fp16": {k: v.half().cpu() for k, v in vae.state_dict().items()},
    }, out_dir / "sana_stageD_selfforcing_best.pt")

    print("\n=== RUNNING FINAL SCIENTIFIC ABLATION SUITE ===", flush=True)
    run_full_ablation_and_eval(student_ema, real_teacher, vae, manifest["val"], pcache, Path(args.webcam_img), device, out_dir, "FINAL_stageD")
    print(f"[ALL STAGES COMPLETE] Checkpoints saved in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
