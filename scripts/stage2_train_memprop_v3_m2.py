"""Stage 2 (Hypothesis 4): Train MemProp-ANE v3 (Coarse-to-Fine 384px Semantic Warp +
Var/Jacobian Gating + Sharpness-Locked Frequency-Split Decoder) on Apple M2 GPU (MPS).

Key Training Fix (Zero L1 Blur Collapse):
  1. Low-Frequency Color/Lighting L1 (48x48 low-pass ONLY) -> immune to 2-3 px FLUX.2 fold/hair shifts!
  2. Shift-Invariant Local High-Freq Energy Loss (Blur15(|HP(e_hat)|) vs Blur15(|HP(et)|)) ->
     penalizes blur directly without punishing 2-3 px spatial phase misalignment!
  3. Shift-Invariant Masked Contextual Loss (Mechrez et al., ECCV '18) + Deep VGG16 (relu3_3, relu4_3) ->
     matches crisp FLUX.2 micro-texture statistics without pixel-alignment blur!
  4. Strict Background Lock + Tight Gate Dice/BCE (kills outer wall/water halo, no 12-clip GAN ripples!).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.models import vgg16, VGG16_Weights
from transformers import AutoModel

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from memprop_model import StaticDinoEncoder
from memprop_v3_model import (
    CoarseToFineSemanticWarper,
    MemPropV3System,
    extract_fine_features,
    pyramid_lowpass,
)
from stage2_train_memprop_m2 import dice_loss


class ShiftInvariantPerceptualCX(nn.Module):
    """Deep VGG16 (relu3_3 + relu4_3) perceptual + Contextual Loss (CX, Mechrez et al. ECCV '18).
    Naturally tolerant to 2-6 px spatial phase shifts between independent FLUX.2 teacher frames.
    """

    def __init__(self, device: torch.device):
        super().__init__()
        feats = vgg16(weights=VGG16_Weights.DEFAULT).features.eval().to(device)
        for p in feats.parameters():
            p.requires_grad_(False)
        self.slice1 = feats[:16]   # relu3_3 (stride 4 -> 96x96 @ 384)
        self.slice2 = feats[16:23] # relu4_3 (stride 8 -> 48x48 @ 384)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _cx_loss(self, f_pred: torch.Tensor, f_targ: torch.Tensor, h: float = 0.5) -> torch.Tensor:
        # Downsample to 24x24 (576 tokens) so B x 576 x 576 cosine matrix is blazing fast on MPS
        fp = F.avg_pool2d(f_pred, kernel_size=2, stride=2)
        ft = F.avg_pool2d(f_targ, kernel_size=2, stride=2)
        B, C, H, W = fp.shape
        # Center features by target mean (standard CX formulation)
        mu = ft.mean(dim=(2, 3), keepdim=True)
        fp_n = F.normalize((fp - mu).flatten(2), dim=1, eps=1e-5)  # [B, C, N]
        ft_n = F.normalize((ft - mu).flatten(2), dim=1, eps=1e-5)  # [B, C, N]
        cos_sim = torch.bmm(fp_n.transpose(1, 2), ft_n)            # [B, N, N]
        d = (1.0 - cos_sim).clamp(min=0.0)
        d_min = d.min(dim=-1, keepdim=True).values
        d_tilde = d / (d_min + 1e-5)
        w = torch.exp((1.0 - d_tilde) / h)
        cx = w / (w.sum(dim=-1, keepdim=True) + 1e-5)
        cx_max = cx.max(dim=-1).values.mean(dim=-1)
        return (-torch.log(cx_max.clamp(min=1e-5))).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        xp = (pred - self.mean) / self.std
        xt = (target - self.mean) / self.std
        p3 = self.slice1(xp)
        t3 = self.slice1(xt)
        p4 = self.slice2(p3)
        t4 = self.slice2(t3)
        # Deep shift-tolerant feature L1 + Contextual texture loss on relu4_3 (48x48 -> 24x24)
        l_vgg = F.l1_loss(p3, t3) * 0.4 + F.l1_loss(p4, t4) * 0.6
        l_cx = self._cx_loss(p4, t4, h=0.5)
        return l_vgg, l_cx


def local_hf_energy_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, out_size: int = 384) -> torch.Tensor:
    """Shift-invariant high-frequency sharpness loss: matches local RMS high-freq energy over
    a 15x15 window so sharp edges shifted by 2-3 px incur 0 penalty while blur spikes loss!
    """
    hp_p = torch.abs(pred - pyramid_lowpass(pred, low_size=48, out_size=out_size))
    hp_t = torch.abs(target - pyramid_lowpass(target, low_size=48, out_size=out_size))
    # Compute local energy envelope via 1/4-res 5x5 avg_pool (~20px window)
    ep = F.avg_pool2d(F.interpolate(hp_p, size=(96, 96), mode="bilinear", align_corners=False), 5, 1, 2)
    et = F.avg_pool2d(F.interpolate(hp_t, size=(96, 96), mode="bilinear", align_corners=False), 5, 1, 2)
    w_s = F.interpolate(weight, size=(96, 96), mode="bilinear", align_corners=False)
    return (torch.abs(ep - et) * w_s).mean()


@torch.no_grad()
def precompute_v3_cache(clips, device: torch.device, size: int = 384, dino_size: int = 280, all_pairs: bool = True):
    dino = StaticDinoEncoder(AutoModel.from_pretrained("facebook/dinov2-small").eval(), img_size=dino_size).to(device).eval()
    warper = CoarseToFineSemanticWarper(grid_size=dino_size // 14, fine_size=96, out_size=size).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    g = dino_size // 14

    def load_t(p):
        im = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    samples = []
    for clip in clips:
        n = len(clip["src"])
        imgs = [load_t(p) for p in clip["src"]]
        eds = [load_t(p) for p in clip["ed"]]
        masks = [F.avg_pool2d(torch.clamp((torch.norm(e - i, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1) for i, e in zip(imgs, eds)]
        toks = [dino((F.interpolate(i, size=(dino_size, dino_size), mode="bilinear", align_corners=False) - mean) / std) for i in imgs]
        f_fines = [extract_fine_features(i, fine_size=96) for i in imgs]
        v_list = [
            F.interpolate(torch.cat([e, e - i, m], dim=1), size=(g, g), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2)
            for i, e, m in zip(imgs, eds, masks)
        ]

        pairs = [(a, b) for a in range(n) for b in range(n) if a != b] if all_pairs else [(0, b) for b in range(1, n)]
        for a, b in pairs:
            mem_v3 = warper(toks[b], toks[a], v_list[a], eds[a], f_fines[a], imgs[b])
            samples.append({
                "clip": clip["name"],
                "a": a,
                "b": b,
                "i0": imgs[a][0].cpu(),
                "e0": eds[a][0].cpu(),
                "m0": masks[a][0].cpu(),
                "it": imgs[b][0].cpu(),
                "et": eds[b][0].cpu(),
                "mt": masks[b][0].cpu(),
                "mem_v3": mem_v3[0].cpu(),
            })
    del dino, warper
    if device.type == "mps":
        torch.mps.empty_cache()
    return samples


def augment_batch(batch, device: torch.device):
    i0 = torch.stack([s["i0"] for s in batch]).to(device)
    e0 = torch.stack([s["e0"] for s in batch]).to(device)
    m0 = torch.stack([s["m0"] for s in batch]).to(device)
    it = torch.stack([s["it"] for s in batch]).to(device)
    et = torch.stack([s["et"] for s in batch]).to(device)
    mt = torch.stack([s["mt"] for s in batch]).to(device)
    mem = torch.stack([s["mem_v3"] for s in batch]).to(device)

    for b in range(it.shape[0]):
        if random.random() < 0.5:
            i0[b] = torch.flip(i0[b], [2]); e0[b] = torch.flip(e0[b], [2]); m0[b] = torch.flip(m0[b], [2])
            it[b] = torch.flip(it[b], [2]); et[b] = torch.flip(et[b], [2]); mt[b] = torch.flip(mt[b], [2])
            mem[b] = torch.flip(mem[b], [2])
        if random.random() < 0.5:
            gain = random.uniform(0.92, 1.08)
            bias = random.uniform(-0.025, 0.025)
            it[b] = (it[b] * gain + bias).clamp(0.0, 1.0)
            et[b] = (et[b] * gain + bias).clamp(0.0, 1.0)
    return i0, e0, m0, it, et, mt, mem


@torch.no_grad()
def evaluate(model, val_samples, device: torch.device, out_grid_path: Path = None, size: int = 384):
    model.eval()
    psnr_o, bg_o, ed_o, sh_o = [], [], [], []
    vis_rows = []
    for s in val_samples:
        i0 = s["i0"].unsqueeze(0).to(device)
        e0 = s["e0"].unsqueeze(0).to(device)
        m0 = s["m0"].unsqueeze(0).to(device)
        it = s["it"].unsqueeze(0).to(device)
        et = s["et"].unsqueeze(0).to(device)
        mt = s["mt"].unsqueeze(0).to(device)
        mem = s["mem_v3"].unsqueeze(0).to(device)

        ours, gate, _, w_mix = model(i0, e0, m0, it, mem)

        def _psnr(a, b, mask=None):
            d = (a - b) ** 2
            mse = (d * mask).sum() / (mask.sum() * 3.0) if (mask is not None and mask.sum() > 10) else d.mean()
            return float(10.0 * torch.log10(1.0 / mse.clamp(min=1e-8)).item())

        bg = (mt < 0.15).float()
        ed = (mt >= 0.15).float()
        psnr_o.append(_psnr(ours, et))
        bg_o.append(_psnr(ours, it, bg))
        if ed.sum() > 10:
            ed_o.append(float(((torch.abs(ours - et) * ed).sum() / (ed.sum() * 3.0)).item()))
            sh_o.append(float(local_hf_energy_loss(ours, et, ed, out_size=size).item()))
        if out_grid_path and s["b"] in (2, 4):
            vis_rows.append((f"{s['clip']} f0->f{s['b']}", it[0].cpu(), et[0].cpu(), gate[0, 0].cpu(), ours[0].cpu()))

    if out_grid_path and vis_rows:
        SZ, PAD = 256, 26
        grid = Image.new("RGB", (SZ * 4, (SZ + PAD) * len(vis_rows)), (14, 17, 24))
        draw = ImageDraw.Draw(grid)
        def to_pil(t):
            return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for r_i, (tag, it_t, et_t, g_t, ou) in enumerate(vis_rows):
            y0 = r_i * (SZ + PAD)
            g_im = Image.fromarray((g_t.clamp(0, 1).numpy() * 255).astype(np.uint8)).convert("RGB").resize((SZ, SZ), Image.LANCZOS)
            for c_i, (lbl, im_p) in enumerate([
                (f"Live ({tag})", to_pil(it_t)),
                ("FLUX.2 Teacher GT", to_pil(et_t)),
                ("v3 Tight Edge Gate", g_im),
                ("MemProp-ANE v3 (Crisp!)", to_pil(ou)),
            ]):
                draw.text((c_i * SZ + 6, y0 + 6), lbl, fill=(225, 245, 255))
                grid.paste(im_p, (c_i * SZ, y0 + PAD))
        grid.save(out_grid_path, quality=92)

    model.train()
    return {
        "psnr_ours": round(float(np.mean(psnr_o)), 2),
        "bg_psnr_ours": round(float(np.mean(bg_o)), 2),
        "edit_l1_ours": round(float(np.mean(ed_o)), 4),
        "sharp_err": round(float(np.mean(sh_o)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "flux2_davis_dataset"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "train_memprop_v3_m2"))
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--base_ch", type=int, default=64)
    ap.add_argument("--size", type=int, default=384)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.data_dir) / "manifest.json").read_text())

    train_clips = [c for c in manifest["clips"] if c["split"] == "train"]
    val_clips = [c for c in manifest["clips"] if c["split"] == "val"]

    t0 = time.time()
    train_samples = precompute_v3_cache(train_clips, device, size=args.size, all_pairs=True)
    val_samples = precompute_v3_cache(val_clips, device, size=args.size, all_pairs=False)
    print(f"[v3-cache] Precomputed {len(train_samples)} train + {len(val_samples)} val samples in {time.time()-t0:.1f}s", flush=True)

    model = MemPropV3System(base_ch=args.base_ch, style_dim=256, out_size=args.size).to(device)
    perc_cx = ShiftInvariantPerceptualCX(device)
    print(f"[model] MemPropV3System: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    m0 = evaluate(model, val_samples, device, out_grid_path=out_dir / "val_v3_step_0000.jpg", size=args.size)
    print(f"[step   0] v3 Init (Coarse2Fine+VarJac) -> PSNR={m0['psnr_ours']:.2f}dB | BG={m0['bg_psnr_ours']:.2f}dB | EdL1={m0['edit_l1_ours']:.4f} | SharpErr={m0['sharp_err']:.4f}", flush=True)

    best_score = -1e9
    history = [{"step": 0, **m0}]
    t_train = time.time()

    for step in range(1, args.steps + 1):
        batch = random.choices(train_samples, k=args.batch_size)
        i0, e0, m0_b, it, et, mt, mem = augment_batch(batch, device)

        opt.zero_grad(set_to_none=True)
        e_hat, gate, gate_logit, _ = model(i0, e0, m0_b, it, mem)

        ed_w = 0.4 + 3.6 * mt
        bg_m = (mt < 0.12).float()
        mt_bin = (mt > 0.25).float()

        # 1. Low-pass color/lighting L1 (ZERO high-freq phase shift penalty!)
        eh_low = pyramid_lowpass(e_hat, low_size=48, out_size=args.size)
        et_low = pyramid_lowpass(et, low_size=48, out_size=args.size)
        l_low = (torch.abs(eh_low - et_low) * ed_w).mean()

        # 2. Exact background preservation (pixel-aligned with live frame I_t!)
        l_bg = (torch.abs(e_hat - it) * bg_m).mean()

        # 3. Shift-invariant local high-frequency sharpness energy loss!
        l_sharp = local_hf_energy_loss(e_hat, et, ed_w, out_size=args.size)

        # 4. Shift-invariant deep VGG + Contextual Texture Loss (CX)
        l_vgg, l_cx = perc_cx(e_hat, et)

        # 5. Tight mask edge snapping (kills outer halo!)
        l_gate = dice_loss(gate, mt_bin) + 0.5 * F.binary_cross_entropy_with_logits(gate_logit, mt)

        loss = 3.5 * l_low + 3.0 * l_bg + 2.5 * l_sharp + 0.45 * l_vgg + 0.35 * l_cx + 0.65 * l_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 15 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if step % 150 == 0 or step == args.steps:
            elapsed = time.time() - t_train
            sps = step / max(elapsed, 1e-3)
            vis_p = out_dir / f"val_v3_step_{step:04d}.jpg"
            vm = evaluate(model, val_samples, device, out_grid_path=vis_p, size=args.size)
            vm["step"] = step
            vm["loss"] = round(float(loss.item()), 4)
            history.append(vm)
            print(
                f"[step {step:4d}/{args.steps}] ({sps:.2f} it/s) loss={loss.item():.4f} | "
                f"Val PSNR={vm['psnr_ours']:.2f} dB | BG={vm['bg_psnr_ours']:.2f} dB | "
                f"EdL1={vm['edit_l1_ours']:.4f} | SharpErr={vm['sharp_err']:.4f}",
                flush=True,
            )
            score = vm["psnr_ours"] + 0.15 * vm["bg_psnr_ours"] - 40.0 * vm["sharp_err"]
            if score > best_score:
                best_score = score
                torch.save({"model": model.state_dict(), "args": vars(args), "val": vm}, out_dir / "memprop_v3_best.pt")

    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2))
    print(f"\nMEMPROP V3 TRAINING DONE in {(time.time()-t_train)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
