"""Stage 2 (Hypothesis 2): Train MemProp-ANE (Zero-Flow DINOv2-Small Semantic Memory + S2D Decoder)
locally on Apple M2 GPU (MPS) with all-pairs (f_a -> f_b) sampling, balanced Edit+Dice+VGG loss,
and periodic torch.mps.empty_cache() for rock-solid M2 stability.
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
from memprop_model import MemPropSystem, StaticDinoEncoder, semantic_memory_read


class PerceptualVGG(nn.Module):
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


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    inter = (pred * target).sum(dim=(1, 2, 3))
    denom = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (1.0 - (2.0 * inter + eps) / denom).mean()


def grad_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return (torch.abs(dx_p - dx_t) * weight[:, :, :, 1:]).mean() + (torch.abs(dy_p - dy_t) * weight[:, :, 1:, :]).mean()


def load_img_t(path: Path, size=384) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)


@torch.no_grad()
def precompute_dino_cache(clips, device, size=384, dino_sz=280, all_pairs=True):
    """Precompute frozen DINOv2-Small patch tokens & memory reads once in ~3 seconds."""
    dino_raw = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    dino = StaticDinoEncoder(dino_raw, img_size=dino_sz).to(device, dtype=torch.float16).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float16).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float16).view(1, 3, 1, 1)
    g = dino_sz // 14

    samples = []
    for clip in clips:
        n_f = len(clip["src"])
        srcs, eds, masks, toks, vals = [], [], [], [], []
        for k in range(n_f):
            it = load_img_t(clip["src"][k], size).unsqueeze(0).to(device)
            et = load_img_t(clip["ed"][k], size).unsqueeze(0).to(device)
            mt = F.avg_pool2d(torch.clamp((torch.norm(et - it, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
            x_d = (F.interpolate(it, size=(dino_sz, dino_sz), mode="bilinear", align_corners=False).to(torch.float16) - mean) / std
            tok = dino(x_d).float()  # [1, 400, 384]
            v = F.interpolate(torch.cat([et, et - it, mt], dim=1), size=(g, g), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2)
            srcs.append(it); eds.append(et); masks.append(mt); toks.append(tok); vals.append(v)

        a_range = range(n_f) if all_pairs else [0]
        for a in a_range:
            for b in range(n_f):
                if not all_pairs and b == 0:
                    continue
                mem_up = semantic_memory_read(toks[b], toks[a], vals[a], grid_size=g, out_size=size)
                samples.append({
                    "clip": clip["name"],
                    "a": a, "b": b,
                    "i0": srcs[a][0].cpu(),
                    "e0": eds[a][0].cpu(),
                    "m0": masks[a][0].cpu(),
                    "it": srcs[b][0].cpu(),
                    "et": eds[b][0].cpu(),
                    "mt": masks[b][0].cpu(),
                    "mem": mem_up[0].cpu(),  # [8, H, W]
                })
    del dino, dino_raw
    if device.type == "mps":
        torch.mps.empty_cache()
    return samples


def augment_batch(batch, device):
    i0 = torch.stack([s["i0"] for s in batch]).to(device)
    e0 = torch.stack([s["e0"] for s in batch]).to(device)
    m0 = torch.stack([s["m0"] for s in batch]).to(device)
    it = torch.stack([s["it"] for s in batch]).to(device)
    et = torch.stack([s["et"] for s in batch]).to(device)
    mt = torch.stack([s["mt"] for s in batch]).to(device)
    mem = torch.stack([s["mem"] for s in batch]).to(device)

    B = it.shape[0]
    for b in range(B):
        if random.random() < 0.5:
            i0[b] = torch.flip(i0[b], [2]); e0[b] = torch.flip(e0[b], [2]); m0[b] = torch.flip(m0[b], [2])
            it[b] = torch.flip(it[b], [2]); et[b] = torch.flip(et[b], [2]); mt[b] = torch.flip(mt[b], [2])
            mem[b] = torch.flip(mem[b], [2])
        # Subtle live brightness/exposure shift on target frame (teaches lighting harmonization!)
        if random.random() < 0.5:
            gain = random.uniform(0.90, 1.10)
            bias = random.uniform(-0.03, 0.03)
            it[b] = (it[b] * gain + bias).clamp(0.0, 1.0)
            et[b] = (et[b] * gain + bias).clamp(0.0, 1.0)
        # Mild spatial jitter on coarse 20x20 memory read so decoder snaps tightly to high-res I_t edges!
        if random.random() < 0.5:
            dx, dy = random.randint(-4, 4), random.randint(-4, 4)
            mem[b] = torch.roll(mem[b], shifts=(dy, dx), dims=(1, 2))

    frame_in = torch.cat([it, mem], dim=1)  # [B, 11, H, W]
    return i0, e0, m0, frame_in, it, et, mt


@torch.no_grad()
def evaluate(model, val_samples, device, out_grid_path: Path = None):
    model.eval()
    psnr_zs, psnr_ours = [], []
    bg_zs, bg_ours = [], []
    ed_zs, ed_ours = [], []
    vis_rows = []

    for s in val_samples:
        i0 = s["i0"].unsqueeze(0).to(device)
        e0 = s["e0"].unsqueeze(0).to(device)
        m0 = s["m0"].unsqueeze(0).to(device)
        it = s["it"].unsqueeze(0).to(device)
        et = s["et"].unsqueeze(0).to(device)
        mt = s["mt"].unsqueeze(0).to(device)
        mem = s["mem"].unsqueeze(0).to(device)

        frame_in = torch.cat([it, mem], dim=1)
        e_read, m_read = mem[:, 0:3], mem[:, 6:7]
        zs_base = (it * (1.0 - m_read) + e_read * m_read).clamp(0.0, 1.0)
        ours, gate, _ = model(i0, e0, m0, frame_in)

        def _psnr(a, b, mask=None):
            d = (a - b) ** 2
            mse = (d * mask).sum() / (mask.sum() * 3.0) if (mask is not None and mask.sum() > 10) else d.mean()
            return float(10.0 * torch.log10(1.0 / mse.clamp(min=1e-8)).item())

        bg = (mt < 0.15).float()
        ed = (mt >= 0.15).float()
        psnr_zs.append(_psnr(zs_base, et)); psnr_ours.append(_psnr(ours, et))
        bg_zs.append(_psnr(zs_base, it, bg)); bg_ours.append(_psnr(ours, it, bg))
        if ed.sum() > 10:
            ed_zs.append(float(((torch.abs(zs_base - et) * ed).sum() / (ed.sum() * 3.0)).item()))
            ed_ours.append(float(((torch.abs(ours - et) * ed).sum() / (ed.sum() * 3.0)).item()))
        if out_grid_path and s["b"] in (2, 4):
            vis_rows.append((f"{s['clip']} f0->f{s['b']}", it[0].cpu(), et[0].cpu(), zs_base[0].cpu(), ours[0].cpu()))

    if out_grid_path and vis_rows:
        SZ, PAD = 256, 26
        grid = Image.new("RGB", (SZ * 4, (SZ + PAD) * len(vis_rows)), (14, 17, 24))
        draw = ImageDraw.Draw(grid)
        def to_pil(t):
            return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((SZ, SZ), Image.LANCZOS)
        for r_i, (tag, it_t, et_t, zb, ou) in enumerate(vis_rows):
            y0 = r_i * (SZ + PAD)
            for c_i, (lbl, im_t) in enumerate([
                (f"Live Frame ({tag})", it_t),
                ("FLUX.2 Teacher GT", et_t),
                ("Zero-Shot DINOv2 Read", zb),
                ("MemProp-ANE (Ours, ~55 FPS)", ou),
            ]):
                draw.text((c_i * SZ + 6, y0 + 6), lbl, fill=(225, 245, 255))
                grid.paste(to_pil(im_t), (c_i * SZ, y0 + PAD))
        grid.save(out_grid_path, quality=92)

    model.train()
    return {
        "psnr_zs": round(float(np.mean(psnr_zs)), 2),
        "psnr_ours": round(float(np.mean(psnr_ours)), 2),
        "bg_psnr_zs": round(float(np.mean(bg_zs)), 2),
        "bg_psnr_ours": round(float(np.mean(bg_ours)), 2),
        "edit_l1_zs": round(float(np.mean(ed_zs)), 4),
        "edit_l1_ours": round(float(np.mean(ed_ours)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "flux2_davis_dataset"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "train_memprop_m2"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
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
    print(f"[dino] Precomputed {len(train_samples)} train (all-pairs) + {len(val_samples)} val samples in {time.time()-t0:.1f}s", flush=True)

    model = MemPropSystem(base_ch=args.base_ch, style_dim=256).to(device)
    vgg = PerceptualVGG(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] MemPropSystem(ch={args.base_ch}): {n_p:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    m0 = evaluate(model, val_samples, device)
    print(f"[step   0] Zero-Shot DINOv2 Val -> PSNR={m0['psnr_zs']:.2f}dB (BG={m0['bg_psnr_zs']:.2f}dB, EdL1={m0['edit_l1_zs']:.4f})", flush=True)

    best_psnr = -1.0
    history = []
    t_train = time.time()

    for step in range(1, args.steps + 1):
        batch = random.choices(train_samples, k=args.batch_size)
        i0, e0, m0_b, frame_in, it, et, mt = augment_batch(batch, device)

        opt.zero_grad(set_to_none=True)
        e_hat, gate, gate_logit = model(i0, e0, m0_b, frame_in)

        # Balanced edit-prioritized loss (prevents gate->0 collapse!)
        ed_w = 0.5 + 3.5 * mt
        bg_m = (mt < 0.12).float()
        mt_bin = (mt > 0.25).float()

        l_edit = (torch.abs(e_hat - et) * ed_w).mean()
        l_bg = (torch.abs(e_hat - it) * bg_m).mean()
        l_vgg = vgg(e_hat, et)
        l_grad = grad_loss(e_hat, et, ed_w)
        l_gate = dice_loss(gate, mt_bin) + 0.5 * F.binary_cross_entropy_with_logits(gate_logit, mt)

        loss = 4.0 * l_edit + 1.5 * l_bg + 0.35 * l_vgg + 0.6 * l_grad + 0.4 * l_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 20 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if step % 100 == 0 or step == args.steps:
            elapsed = time.time() - t_train
            sps = step / max(elapsed, 1e-3)
            vis_p = out_dir / f"val_memprop_step_{step:04d}.jpg" if (step % 200 == 0 or step == args.steps) else None
            vm = evaluate(model, val_samples, device, out_grid_path=vis_p)
            vm["step"] = step
            vm["loss"] = round(float(loss.item()), 4)
            history.append(vm)
            print(
                f"[step {step:4d}/{args.steps}] ({sps:.2f} it/s) loss={loss.item():.4f} | "
                f"Val PSNR: {vm['psnr_zs']:.2f} -> {vm['psnr_ours']:.2f} dB (+{vm['psnr_ours']-vm['psnr_zs']:.2f}) | "
                f"BG: {vm['bg_psnr_zs']:.2f} -> {vm['bg_psnr_ours']:.2f} dB | "
                f"EdL1: {vm['edit_l1_zs']:.4f} -> {vm['edit_l1_ours']:.4f}",
                flush=True,
            )
            if vm["psnr_ours"] > best_psnr:
                best_psnr = vm["psnr_ours"]
                torch.save({"model": model.state_dict(), "args": vars(args), "val": vm}, out_dir / "memprop_best.pt")

    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2))
    print(f"\nMEMPROP TRAINING DONE in {(time.time()-t_train)/60:.1f} min | Best Val PSNR={best_psnr:.2f} dB -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
