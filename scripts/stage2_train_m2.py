"""Stage 2: Train EdgeProp-ANE (6.73M params, 8.95 ms / 111.8 FPS on Apple M2 ANE) locally on Apple M2 GPU (MPS).

Combines:
  1. Real multi-frame FLUX.2-klein-4B teacher pairs on DAVIS-2017 clips (real 3D motion & disocclusions).
  2. On-the-fly self-supervised warp-halo, disocclusion-blob, and live-lighting augmentation so the
     student learns crisp boundary repair, disocclusion synthesis (via Keyframe Style FiLM), and
     exact unedited pixel locking (g_t -> 0).
  3. Held-out DAVIS validation + live visual comparison against zero-shot RAFT-Small warp.
"""
import argparse
import json
import math
import os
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
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
from edgeprop_model import EdgePropSystem


class PerceptualVGG(nn.Module):
    """Frozen multi-scale VGG16 perceptual feature loss (MPS FP16 fast)."""

    def __init__(self, device):
        super().__init__()
        feats = vgg16(weights=VGG16_Weights.DEFAULT).features[:16].eval().to(device)
        for p in feats.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList([feats[:4], feats[4:9], feats[9:16]])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = (pred - self.mean) / self.std
        y = (target - self.mean) / self.std
        loss = 0.0
        for sl in self.slices:
            x = sl(x)
            y = sl(y)
            loss = loss + F.l1_loss(x, y)
        return loss / len(self.slices)


def grad_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    wx = weight[:, :, :, 1:]
    wy = weight[:, :, 1:, :]
    return (torch.abs(dx_p - dx_t) * wx).mean() + (torch.abs(dy_p - dy_t) * wy).mean()


def load_img_t(path: Path, size=384) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)


@torch.no_grad()
def precompute_flow_warps(raft, clips, device, size=384):
    """Precompute RAFT-Small backward+forward flow warps for every (keyframe 0 -> frame t) pair once."""
    samples = []
    yy, xx = torch.meshgrid(
        torch.arange(size, device=device, dtype=torch.float32),
        torch.arange(size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    for clip in clips:
        i0 = load_img_t(clip["src"][0], size).unsqueeze(0).to(device)
        e0 = load_img_t(clip["ed"][0], size).unsqueeze(0).to(device)
        m0 = torch.clamp((torch.norm(e0 - i0, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0)
        # Smooth m0 slightly
        m0 = F.avg_pool2d(m0, 3, stride=1, padding=1)

        i0_r = F.interpolate(i0 * 2.0 - 1.0, size=(256, 256), mode="bilinear", align_corners=False)
        for k in range(len(clip["src"])):
            it = load_img_t(clip["src"][k], size).unsqueeze(0).to(device)
            et = load_img_t(clip["ed"][k], size).unsqueeze(0).to(device)
            mt = torch.clamp((torch.norm(et - it, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0)
            mt = F.avg_pool2d(mt, 3, stride=1, padding=1)

            if k == 0:
                w_e0 = e0.clone()
                w_m0 = m0.clone()
                fb_conf = torch.ones_like(m0)
            else:
                it_r = F.interpolate(it * 2.0 - 1.0, size=(256, 256), mode="bilinear", align_corners=False)
                f_t20 = raft(it_r, i0_r, num_flow_updates=6)[-1]
                f_02t = raft(i0_r, it_r, num_flow_updates=6)[-1]
                f_up = F.interpolate(f_t20, size=(size, size), mode="bilinear", align_corners=False) * (size / 256.0)
                f_rev = F.interpolate(f_02t, size=(size, size), mode="bilinear", align_corners=False) * (size / 256.0)
                grid = torch.stack(
                    [(xx + f_up[0, 0]) / ((size - 1) / 2.0) - 1.0,
                     (yy + f_up[0, 1]) / ((size - 1) / 2.0) - 1.0],
                    dim=-1,
                ).unsqueeze(0)
                w_rev = F.grid_sample(f_rev, grid, mode="bilinear", padding_mode="border", align_corners=True)
                fb_err = torch.norm(f_up + w_rev, dim=1, keepdim=True)
                fb_conf = torch.clamp(1.0 - (fb_err - 2.0) / 8.0, 0.0, 1.0)
                w_e0 = F.grid_sample(e0, grid, mode="bilinear", padding_mode="border", align_corners=True)
                w_m0 = F.grid_sample(m0, grid, mode="bilinear", padding_mode="border", align_corners=True)

            samples.append({
                "clip": clip["name"],
                "frame_idx": k,
                "i0": i0[0].cpu(),
                "e0": e0[0].cpu(),
                "m0": m0[0].cpu(),
                "it": it[0].cpu(),
                "et": et[0].cpu(),
                "mt": mt[0].cpu(),
                "w_e0": w_e0[0].cpu(),
                "w_m0": w_m0[0].cpu(),
                "fb_conf": fb_conf[0].cpu(),
            })
    return samples


def augment_batch(batch, device):
    """On-the-fly realistic warp-halo, disocclusion-hole, horizontal flip, and live lighting augmentation."""
    i0 = torch.stack([s["i0"] for s in batch]).to(device)
    e0 = torch.stack([s["e0"] for s in batch]).to(device)
    m0 = torch.stack([s["m0"] for s in batch]).to(device)
    it = torch.stack([s["it"] for s in batch]).to(device)
    et = torch.stack([s["et"] for s in batch]).to(device)
    mt = torch.stack([s["mt"] for s in batch]).to(device)
    w_e0 = torch.stack([s["w_e0"] for s in batch]).to(device)
    w_m0 = torch.stack([s["w_m0"] for s in batch]).to(device)
    fb_conf = torch.stack([s["fb_conf"] for s in batch]).to(device)

    B, _, H, W = it.shape
    for b in range(B):
        # 1. Random horizontal flip
        if random.random() < 0.5:
            i0[b] = torch.flip(i0[b], [2]); e0[b] = torch.flip(e0[b], [2]); m0[b] = torch.flip(m0[b], [2])
            it[b] = torch.flip(it[b], [2]); et[b] = torch.flip(et[b], [2]); mt[b] = torch.flip(mt[b], [2])
            w_e0[b] = torch.flip(w_e0[b], [2]); w_m0[b] = torch.flip(w_m0[b], [2]); fb_conf[b] = torch.flip(fb_conf[b], [2])

        # 2. Random warp-boundary misalignment / halo simulation (teaches halo removal!)
        if random.random() < 0.70:
            dx = random.randint(-5, 5)
            dy = random.randint(-5, 5)
            w_e0[b] = torch.roll(w_e0[b], shifts=(dy, dx), dims=(1, 2))
            w_m0[b] = torch.roll(w_m0[b], shifts=(dy, dx), dims=(1, 2))
            # Occasionally dilate w_m0 to simulate background halo bleed around hair/object edge
            if random.random() < 0.5:
                w_m0[b : b + 1] = F.max_pool2d(w_m0[b : b + 1], 7, stride=1, padding=3)

        # 3. Random disocclusion dropout blobs inside edited region (teaches FiLM disocclusion synthesis!)
        if random.random() < 0.65:
            ys, xs = torch.where(mt[b, 0] > 0.35)
            if len(ys) > 30:
                idx = random.randint(0, len(ys) - 1)
                cy, cx = int(ys[idx].item()), int(xs[idx].item())
                rh, rw = random.randint(12, 42), random.randint(12, 42)
                y0, y1 = max(0, cy - rh), min(H, cy + rh)
                x0, x1 = max(0, cx - rw), min(W, cx + rw)
                w_e0[b, :, y0:y1, x0:x1] = it[b, :, y0:y1, x0:x1]
                w_m0[b, :, y0:y1, x0:x1] *= random.uniform(0.0, 0.3)
                fb_conf[b, :, y0:y1, x0:x1] = 0.0

        # 4. Random live lighting / exposure shift on target frame I_t & E_t (teaches relighting harmonization!)
        if random.random() < 0.5:
            gain = random.uniform(0.88, 1.12)
            bias = random.uniform(-0.04, 0.04)
            it[b] = (it[b] * gain + bias).clamp(0.0, 1.0)
            et[b] = (et[b] * gain + bias).clamp(0.0, 1.0)

    frame_in = torch.cat([it, w_e0, w_m0, fb_conf], dim=1)
    return i0, e0, m0, frame_in, it, et, mt, fb_conf


@torch.no_grad()
def evaluate(model, val_samples, device, out_grid_path: Path = None):
    model.eval()
    psnr_warp, psnr_ours = [], []
    bg_psnr_warp, bg_psnr_ours = [], []
    edit_l1_warp, edit_l1_ours = [], []
    vis_rows = []

    for s in val_samples:
        if s["frame_idx"] == 0:
            continue
        i0 = s["i0"].unsqueeze(0).to(device)
        e0 = s["e0"].unsqueeze(0).to(device)
        m0 = s["m0"].unsqueeze(0).to(device)
        it = s["it"].unsqueeze(0).to(device)
        et = s["et"].unsqueeze(0).to(device)
        mt = s["mt"].unsqueeze(0).to(device)
        w_e0 = s["w_e0"].unsqueeze(0).to(device)
        w_m0 = s["w_m0"].unsqueeze(0).to(device)
        fb = s["fb_conf"].unsqueeze(0).to(device)

        frame_in = torch.cat([it, w_e0, w_m0, fb], dim=1)
        warp_base = (it * (1.0 - w_m0) + w_e0 * w_m0).clamp(0.0, 1.0)
        ours, gate = model(i0, e0, m0, frame_in)

        def _psnr(a, b, mask=None):
            d = (a - b) ** 2
            if mask is not None and mask.sum() > 10:
                mse = (d * mask).sum() / (mask.sum() * 3.0)
            else:
                mse = d.mean()
            return float(10.0 * torch.log10(1.0 / mse.clamp(min=1e-8)).item())

        bg_m = (mt < 0.15).float()
        ed_m = (mt >= 0.15).float()
        psnr_warp.append(_psnr(warp_base, et))
        psnr_ours.append(_psnr(ours, et))
        bg_psnr_warp.append(_psnr(warp_base, it, bg_m))
        bg_psnr_ours.append(_psnr(ours, it, bg_m))
        if ed_m.sum() > 10:
            edit_l1_warp.append(float(((torch.abs(warp_base - et) * ed_m).sum() / (ed_m.sum() * 3.0)).item()))
            edit_l1_ours.append(float(((torch.abs(ours - et) * ed_m).sum() / (ed_m.sum() * 3.0)).item()))

        if out_grid_path and len(vis_rows) < 6 and s["frame_idx"] in (2, 3, 4):
            vis_rows.append((f"{s['clip']} f{s['frame_idx']}", it[0].cpu(), et[0].cpu(), warp_base[0].cpu(), ours[0].cpu()))

    if out_grid_path and vis_rows:
        SZ, PAD = 256, 26
        grid = Image.new("RGB", (SZ * 4, (SZ + PAD) * len(vis_rows)), (14, 17, 24))
        draw = ImageDraw.Draw(grid)
        def to_pil(t):
            return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for r_i, (tag, it, et, wb, ou) in enumerate(vis_rows):
            y0 = r_i * (SZ + PAD)
            for c_i, (lbl, im_t) in enumerate([
                (f"Live Input ({tag})", it),
                ("FLUX.2 Teacher GT", et),
                ("Zero-Shot RAFT Warp", wb),
                ("EdgeProp-ANE (Ours, 25+ FPS)", ou),
            ]):
                draw.text((c_i * SZ + 6, y0 + 6), lbl, fill=(225, 245, 255))
                grid.paste(to_pil(im_t), (c_i * SZ, y0 + PAD))
        grid.save(out_grid_path, quality=92)

    model.train()
    return {
        "psnr_warp": round(float(np.mean(psnr_warp)), 2),
        "psnr_ours": round(float(np.mean(psnr_ours)), 2),
        "bg_psnr_warp": round(float(np.mean(bg_psnr_warp)), 2),
        "bg_psnr_ours": round(float(np.mean(bg_psnr_ours)), 2),
        "edit_l1_warp": round(float(np.mean(edit_l1_warp)), 4),
        "edit_l1_ours": round(float(np.mean(edit_l1_ours)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "flux2_davis_dataset"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "train_m2"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base_ch", type=int, default=64)
    ap.add_argument("--size", type=int, default=384)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())

    train_clips = [c for c in manifest["clips"] if c["split"] == "train"]
    val_clips = [c for c in manifest["clips"] if c["split"] == "val"]
    print(f"[data] Train clips={len(train_clips)} | Val clips={len(val_clips)} | Device={device}", flush=True)

    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    t0 = time.time()
    train_samples = precompute_flow_warps(raft, train_clips, device, size=args.size)
    val_samples = precompute_flow_warps(raft, val_clips, device, size=args.size)
    del raft
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"[flow] Precomputed {len(train_samples)} train + {len(val_samples)} val warped frames in {time.time()-t0:.1f}s", flush=True)

    model = EdgePropSystem(base_ch=args.base_ch, style_dim=256).to(device)
    vgg = PerceptualVGG(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] EdgePropSystem(ch={args.base_ch}): {n_p:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    # Initial zero-shot baseline check
    m0 = evaluate(model, val_samples, device)
    print(f"[step    0] Val baseline -> Warp PSNR={m0['psnr_warp']:.2f}dB (BG={m0['bg_psnr_warp']:.2f}dB, EdL1={m0['edit_l1_warp']:.4f})", flush=True)

    best_psnr = -1.0
    history = []
    t_train = time.time()

    for step in range(1, args.steps + 1):
        batch = random.choices(train_samples, k=args.batch_size)
        i0, e0, m0_b, frame_in, it, et, mt, fb_conf = augment_batch(batch, device)

        opt.zero_grad(set_to_none=True)
        e_hat, gate = model(i0, e0, m0_b, frame_in)

        # Focused weights: extra emphasis on edited pixels + disocclusions + strict background lock
        ed_w = 1.0 + 3.0 * mt + 3.0 * (1.0 - fb_conf) * mt
        bg_m = (mt < 0.12).float()

        l_edit = (torch.abs(e_hat - et) * ed_w).mean()
        l_bg = (torch.abs(e_hat - it) * bg_m).mean()
        l_vgg = vgg(e_hat, et)
        l_grad = grad_loss(e_hat, et, ed_w)
        l_gate = F.l1_loss(gate, mt)

        loss = 2.0 * l_edit + 4.0 * l_bg + 0.25 * l_vgg + 0.5 * l_grad + 0.3 * l_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == args.steps:
            elapsed = time.time() - t_train
            sps = step / max(elapsed, 1e-3)
            vis_p = out_dir / f"val_step_{step:04d}.jpg" if (step % 500 == 0 or step == args.steps) else None
            vm = evaluate(model, val_samples, device, out_grid_path=vis_p)
            vm["step"] = step
            vm["loss"] = round(float(loss.item()), 4)
            history.append(vm)
            print(
                f"[step {step:4d}/{args.steps}] ({sps:.2f} it/s) loss={loss.item():.4f} | "
                f"Val PSNR: {vm['psnr_warp']:.2f} -> {vm['psnr_ours']:.2f} dB (+{vm['psnr_ours']-vm['psnr_warp']:.2f}) | "
                f"BG: {vm['bg_psnr_warp']:.2f} -> {vm['bg_psnr_ours']:.2f} dB | "
                f"EdL1: {vm['edit_l1_warp']:.4f} -> {vm['edit_l1_ours']:.4f}",
                flush=True,
            )
            if vm["psnr_ours"] > best_psnr:
                best_psnr = vm["psnr_ours"]
                torch.save({"model": model.state_dict(), "args": vars(args), "val": vm}, out_dir / "edgeprop_best.pt")

    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2))
    print(f"\nTRAINING DONE in {(time.time()-t_train)/60:.1f} min | Best Val PSNR={best_psnr:.2f} dB -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
