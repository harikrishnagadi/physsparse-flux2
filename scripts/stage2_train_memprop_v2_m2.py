"""Stage 2 (Hypothesis 3): Train MemProp-ANE v2 (Guided-Filter + High-Freq Detail Skip + PatchGAN)
on Apple M2 GPU (MPS) with Laplacian High-Freq Loss + VGG16 + Hinge PatchGAN + Dice/BCE Gate Loss.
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

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from memprop_v2_model import MemPropV2System, box_filter
from stage2_train_memprop_m2 import PerceptualVGG, dice_loss, grad_loss, precompute_dino_cache


class PatchGANDiscriminator(nn.Module):
    """Lightweight 4-layer PatchGAN discriminator (~0.65M params, training-only -> 0 ms ANE cost!)."""

    def __init__(self, in_ch: int = 6):
        super().__init__()
        # Conditioned on [I_t (3), E (3)] so discriminator judges edit realism + seam quality!
        self.net = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_ch, 48, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(48, 96, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(96, 192, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(192, 192, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(192, 1, 3, stride=1, padding=1),
        )

    def forward(self, i_t: torch.Tensor, e_img: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([i_t, e_img], dim=1))


def highfreq_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hp = pred - box_filter(pred, r=5)
    ht = target - box_filter(target, r=5)
    return (torch.abs(hp - ht) * weight).mean()


def augment_batch(batch, device):
    i0 = torch.stack([s["i0"] for s in batch]).to(device)
    e0 = torch.stack([s["e0"] for s in batch]).to(device)
    m0 = torch.stack([s["m0"] for s in batch]).to(device)
    it = torch.stack([s["it"] for s in batch]).to(device)
    et = torch.stack([s["et"] for s in batch]).to(device)
    mt = torch.stack([s["mt"] for s in batch]).to(device)
    mem = torch.stack([s["mem"] for s in batch]).to(device)

    for b in range(it.shape[0]):
        if random.random() < 0.5:
            i0[b] = torch.flip(i0[b], [2]); e0[b] = torch.flip(e0[b], [2]); m0[b] = torch.flip(m0[b], [2])
            it[b] = torch.flip(it[b], [2]); et[b] = torch.flip(et[b], [2]); mt[b] = torch.flip(mt[b], [2])
            mem[b] = torch.flip(mem[b], [2])
        if random.random() < 0.5:
            gain = random.uniform(0.90, 1.10)
            bias = random.uniform(-0.03, 0.03)
            it[b] = (it[b] * gain + bias).clamp(0.0, 1.0)
            et[b] = (et[b] * gain + bias).clamp(0.0, 1.0)
        if random.random() < 0.45:
            dx, dy = random.randint(-3, 3), random.randint(-3, 3)
            mem[b] = torch.roll(mem[b], shifts=(dy, dx), dims=(1, 2))
    return i0, e0, m0, it, et, mt, mem


@torch.no_grad()
def evaluate(model, val_samples, device, out_grid_path: Path = None):
    model.eval()
    psnr_o, bg_o, ed_o, hf_o = [], [], [], []
    vis_rows = []

    for s in val_samples:
        i0 = s["i0"].unsqueeze(0).to(device)
        e0 = s["e0"].unsqueeze(0).to(device)
        m0 = s["m0"].unsqueeze(0).to(device)
        it = s["it"].unsqueeze(0).to(device)
        et = s["et"].unsqueeze(0).to(device)
        mt = s["mt"].unsqueeze(0).to(device)
        mem = s["mem"].unsqueeze(0).to(device)

        ours, gate, _, mg = model(i0, e0, m0, it, mem)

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
            hf_o.append(float(highfreq_loss(ours, et, ed).item()))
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
                (f"Live Frame ({tag})", to_pil(it_t)),
                ("FLUX.2 Teacher GT", to_pil(et_t)),
                ("v2 Learned Edge Gate", g_im),
                ("MemProp-ANE v2 (Sharp!)", to_pil(ou)),
            ]):
                draw.text((c_i * SZ + 6, y0 + 6), lbl, fill=(225, 245, 255))
                grid.paste(im_p, (c_i * SZ, y0 + PAD))
        grid.save(out_grid_path, quality=92)

    model.train()
    return {
        "psnr_ours": round(float(np.mean(psnr_o)), 2),
        "bg_psnr_ours": round(float(np.mean(bg_o)), 2),
        "edit_l1_ours": round(float(np.mean(ed_o)), 4),
        "hf_l1_ours": round(float(np.mean(hf_o)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "flux2_davis_dataset"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "train_memprop_v2_m2"))
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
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
    train_samples = precompute_dino_cache(train_clips, device, size=args.size, all_pairs=True)
    val_samples = precompute_dino_cache(val_clips, device, size=args.size, all_pairs=False)
    print(f"[dino] Precomputed {len(train_samples)} train + {len(val_samples)} val samples in {time.time()-t0:.1f}s", flush=True)

    model = MemPropV2System(base_ch=args.base_ch, style_dim=256).to(device)
    disc = PatchGANDiscriminator(in_ch=6).to(device)
    vgg = PerceptualVGG(device)
    print(f"[model] MemPropV2System: {sum(p.numel() for p in model.parameters())/1e6:.2f}M | Disc: {sum(p.numel() for p in disc.parameters())/1e6:.2f}M", flush=True)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)

    m0 = evaluate(model, val_samples, device)
    print(f"[step   0] v2 Init (Guided+HiFreq) -> PSNR={m0['psnr_ours']:.2f}dB | BG={m0['bg_psnr_ours']:.2f}dB | EdL1={m0['edit_l1_ours']:.4f} | HfL1={m0['hf_l1_ours']:.4f}", flush=True)

    best_score = -1e9
    history = []
    t_train = time.time()

    for step in range(1, args.steps + 1):
        batch = random.choices(train_samples, k=args.batch_size)
        i0, e0, m0_b, it, et, mt, mem = augment_batch(batch, device)

        # 1. Discriminator step (Hinge GAN after step 50 warmup so generator stabilizes first)
        use_gan = step > 50
        e_hat, gate, gate_logit, _ = model(i0, e0, m0_b, it, mem)
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            d_real = disc(it, et)
            d_fake = disc(it, e_hat.detach())
            loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
            loss_d.backward()
            opt_d.step()

        # 2. Generator step
        opt_g.zero_grad(set_to_none=True)
        ed_w = 0.5 + 3.5 * mt
        bg_m = (mt < 0.12).float()
        mt_bin = (mt > 0.25).float()

        l_edit = (torch.abs(e_hat - et) * ed_w).mean()
        l_bg = (torch.abs(e_hat - it) * bg_m).mean()
        l_hf = highfreq_loss(e_hat, et, ed_w)
        l_vgg = vgg(e_hat, et)
        l_grad = grad_loss(e_hat, et, ed_w)
        l_gate = dice_loss(gate, mt_bin) + 0.5 * F.binary_cross_entropy_with_logits(gate_logit, mt)
        l_gan = (-disc(it, e_hat).mean()) if use_gan else torch.tensor(0.0, device=device)

        loss_g = 3.5 * l_edit + 2.0 * l_bg + 2.5 * l_hf + 0.45 * l_vgg + 0.6 * l_grad + 0.45 * l_gate + 0.025 * l_gan
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()
        sched_g.step()

        if step % 15 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if step % 150 == 0 or step == args.steps:
            elapsed = time.time() - t_train
            sps = step / max(elapsed, 1e-3)
            vis_p = out_dir / f"val_v2_step_{step:04d}.jpg"
            vm = evaluate(model, val_samples, device, out_grid_path=vis_p)
            vm["step"] = step
            vm["loss_g"] = round(float(loss_g.item()), 4)
            history.append(vm)
            print(
                f"[step {step:4d}/{args.steps}] ({sps:.2f} it/s) loss={loss_g.item():.4f} | "
                f"Val PSNR={vm['psnr_ours']:.2f} dB | BG={vm['bg_psnr_ours']:.2f} dB | "
                f"EdL1={vm['edit_l1_ours']:.4f} | HfL1={vm['hf_l1_ours']:.4f}",
                flush=True,
            )
            # Save best balanced checkpoint (PSNR - 15*HfL1 rewards both fidelity & sharpness!)
            score = vm["psnr_ours"] - 10.0 * vm["hf_l1_ours"]
            if score > best_score:
                best_score = score
                torch.save({"model": model.state_dict(), "args": vars(args), "val": vm}, out_dir / "memprop_v2_best.pt")

    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2))
    print(f"\nMEMPROP V2 TRAINING DONE in {(time.time()-t_train)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
