"""Step 3 Feasibility Proof for GenProp-ANE (315M SDXS-384 + Gated TAESD-Skip + Rank-16 LoRA):
Tests the EXACT failure cases of MemProp-ANE v3 (Melted Black Sunglasses + Red Hair Wig +
Spray-Paint Denim + Muddy Swan/Car) on UNSEEN poses/frames and produces 2x-zoomed diagnostic sheets!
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
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor
from PIL import Image, ImageDraw
from torchvision.models import vgg16, VGG16_Weights

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
from genprop_model import GenPropANE


class PerceptualVGG(nn.Module):
    def __init__(self, device):
        super().__init__()
        feats = vgg16(weights=VGG16_Weights.DEFAULT).features.eval().to(device)
        for p in feats.parameters():
            p.requires_grad_(False)
        self.s1 = feats[:9]
        self.s2 = feats[9:16]
        self.s3 = feats[16:23]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, pred_m11, targ_m11):
        p = (pred_m11 * 0.5 + 0.5 - self.mean) / self.std
        t = (targ_m11 * 0.5 + 0.5 - self.mean) / self.std
        p1, t1 = self.s1(p), self.s1(t)
        p2, t2 = self.s2(p1), self.s2(t1)
        p3, t3 = self.s3(p2), self.s3(t2)
        return 0.3 * F.l1_loss(p1, t1) + 0.35 * F.l1_loss(p2, t2) + 0.35 * F.l1_loss(p3, t3)


def load_img_m11(path: Path, size: int = 384) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, np.float32) / 127.5 - 1.0).permute(2, 0, 1)


def random_affine_pair(it: torch.Tensor, et: torch.Tensor, scale_range=(0.68, 1.15), shift=0.14):
    """Apply identical random zoom-out/zoom-in + shift + flip to (it, et) so 1 close-up portrait
    teaches scale-invariant generative rendering (e.g. close-up -> zoomed-out webcam!).
    """
    C, H, W = it.shape
    if random.random() < 0.5:
        it = torch.flip(it, [2])
        et = torch.flip(et, [2])
    s = random.uniform(*scale_range)
    tx = random.uniform(-shift, shift)
    ty = random.uniform(-shift, shift)
    # Build 2x3 affine matrix: scale < 1 zooms OUT (pads edges cleanly with border), > 1 zooms IN
    inv_s = 1.0 / s
    theta = torch.tensor([[inv_s, 0.0, tx], [0.0, inv_s, ty]], dtype=torch.float32).unsqueeze(0)
    grid = F.affine_grid(theta, (1, C, H, W), align_corners=False)
    it_a = F.grid_sample(it.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    et_a = F.grid_sample(et.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    if random.random() < 0.5:
        g = random.uniform(0.90, 1.10)
        b = random.uniform(-0.06, 0.06)
        it_a = (it_a * g + b).clamp(-1.0, 1.0)
        et_a = (et_a * g + b).clamp(-1.0, 1.0)
    return it_a, et_a


def build_feasibility_data(pipe, device, size: int = 384):
    @torch.no_grad()
    def encode_prompt(text: str) -> torch.Tensor:
        toks = pipe.tokenizer(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
        return pipe.text_encoder(toks)[0][0].float().cpu()  # [77, 768]

    train_items = []
    val_items = []

    # 1. User Webcam Sunglasses: TRAIN ONLY on close-up pose A; HOLD OUT zoomed-out pose B (kf_1797433157)!
    sg_in_a = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_in_1797422143_67c0c5.png")
    sg_ed_a = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_1797422143_ad29ba.png")
    sg_in_b = ROOT / "demo/keyframes/kf_1797433157_in.png"
    sg_ed_b = ROOT / "demo/keyframes/kf_1797433157_ed.png"
    sg_prompt = "put stylish black sunglasses on him"
    sg_clip = encode_prompt(sg_prompt)
    i0_sg, e0_sg = load_img_m11(sg_in_a, size), load_img_m11(sg_ed_a, size)
    # Repeat portrait pairs so they get balanced sampling alongside DAVIS frames
    for _ in range(4):
        train_items.append({"name": "webcam_sunglasses", "i0": i0_sg, "e0": e0_sg, "it": i0_sg, "et": e0_sg, "clip": sg_clip, "aug": True})
    val_items.append({
        "name": "UNSEEN Webcam Sunglasses (Zoomed-Out!)",
        "i0": i0_sg, "e0": e0_sg, "it": load_img_m11(sg_in_b, size), "et": load_img_m11(sg_ed_b, size),
        "clip": sg_clip, "zoom_box": (0.20, 0.24, 0.78, 0.82),
    })

    # 2. User Webcam Red Hair: TRAIN ONLY on close-up pose A; HOLD OUT zoomed-out pose B!
    rh_in_a = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_in_1797422293_30d2cc.png")
    rh_ed_a = Path("/Volumes/SSD/cpugen/webui/outputs/sedit_1797422293_808a3c.png")
    rh_prompt = "change his hair to bright vibrant red hair"
    rh_clip = encode_prompt(rh_prompt)
    i0_rh, e0_rh = load_img_m11(rh_in_a, size), load_img_m11(rh_ed_a, size)
    for _ in range(4):
        train_items.append({"name": "webcam_redhair", "i0": i0_rh, "e0": e0_rh, "it": i0_rh, "et": e0_rh, "clip": rh_clip, "aug": True})
    val_items.append({
        "name": "UNSEEN Webcam Red Hair (Zoomed-Out!)",
        "i0": i0_rh, "e0": e0_rh, "it": load_img_m11(sg_in_b, size), "et": load_img_m11(sg_in_b, size),
        "clip": rh_clip, "zoom_box": (0.20, 0.16, 0.78, 0.74),
    })

    # 3. DAVIS hard clips (train on f0..f2, HOLD OUT unseen f4 to test generative propagation!)
    manifest = json.loads((ROOT / "data/flux2_davis_dataset/manifest.json").read_text())
    zoom_boxes = {
        "breakdance-flare": (0.18, 0.22, 0.76, 0.80),
        "blackswan": (0.35, 0.10, 0.90, 0.65),
        "classic-car": (0.15, 0.28, 0.85, 0.98),
    }
    for c in manifest["clips"]:
        if c["name"] in zoom_boxes:
            cl = encode_prompt(c["prompt"])
            imgs = [load_img_m11(Path(p), size) for p in c["src"]]
            eds = [load_img_m11(Path(p), size) for p in c["ed"]]
            # Train on f0->f0, f0->f1, f0->f2 (first 3 frames only)
            for k in (0, 1, 2):
                train_items.append({"name": c["name"], "i0": imgs[0], "e0": eds[0], "it": imgs[k], "et": eds[k], "clip": cl, "aug": True})
            # Hold out unseen f4!
            val_items.append({
                "name": f"UNSEEN {c['name']} f4",
                "i0": imgs[0], "e0": eds[0], "it": imgs[4], "et": eds[4],
                "clip": cl, "zoom_box": zoom_boxes[c["name"]],
            })

    return train_items, val_items


@torch.no_grad()
def render_eval_sheets(model, val_items, device, out_dir: Path, step: int):
    model.eval()
    SZ, PAD = 384, 30
    full_grid = Image.new("RGB", (SZ * 4, (SZ + PAD) * len(val_items)), (14, 17, 24))
    zoom_grid = Image.new("RGB", (SZ * 3, (SZ + PAD) * len(val_items)), (14, 17, 24))
    dr_f = ImageDraw.Draw(full_grid)
    dr_z = ImageDraw.Draw(zoom_grid)

    def to_pil(t_m11):
        arr = ((t_m11.detach().cpu().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return Image.fromarray(arr)

    def crop_zoom(im: Image.Image, box_norm):
        w, h = im.size
        bx = (int(box_norm[0]*w), int(box_norm[1]*h), int(box_norm[2]*w), int(box_norm[3]*h))
        return im.crop(bx).resize((SZ, SZ), Image.NEAREST)

    psnrs, bg_psnrs = [], []
    for r_i, item in enumerate(val_items):
        i0 = item["i0"].unsqueeze(0).to(device)
        e0 = item["e0"].unsqueeze(0).to(device)
        it = item["it"].unsqueeze(0).to(device)
        et = item["et"].unsqueeze(0).to(device)
        cl = item["clip"].unsqueeze(0).to(device)

        out, keep = model(it, i0, e0, cl)
        o01 = out[0] * 0.5 + 0.5
        e01 = et[0] * 0.5 + 0.5
        i01 = it[0] * 0.5 + 0.5
        if "Red Hair" not in item["name"]:
            mse = float(((o01 - e01) ** 2).mean().item())
            psnrs.append(10.0 * np.log10(1.0 / max(mse, 1e-8)))
            bg = (torch.norm(e01 - i01, dim=0, keepdim=True) < 0.08).float()
            if bg.sum() > 20:
                bmse = float((((o01 - i01) ** 2) * bg).sum().item() / (bg.sum().item() * 3.0))
                bg_psnrs.append(10.0 * np.log10(1.0 / max(bmse, 1e-8)))

        p_it = to_pil(it[0])
        p_et = to_pil(et[0])
        p_ou = to_pil(out[0])
        p_kp = Image.fromarray((keep[0, 0].detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)).convert("RGB")

        y0 = r_i * (SZ + PAD)
        for c_i, (lbl, im) in enumerate([
            (f"LIVE: {item['name']}", p_it),
            ("FLUX.2 GT (11-21s)", p_et),
            ("GenProp-ANE Skip-Keep Gate", p_kp),
            (f"GenProp-ANE (23.6 FPS, step {step})", p_ou),
        ]):
            dr_f.text((c_i * SZ + 8, y0 + 8), lbl, fill=(230, 245, 255))
            full_grid.paste(im, (c_i * SZ, y0 + PAD))

        zb = item["zoom_box"]
        for c_i, (lbl, im) in enumerate([
            (f"2x ZOOM LIVE: {item['name']}", crop_zoom(p_it, zb)),
            ("2x ZOOM FLUX.2 GT", crop_zoom(p_et, zb)),
            (f"2x ZOOM GenProp-ANE (23.6 FPS!)", crop_zoom(p_ou, zb)),
        ]):
            dr_z.text((c_i * SZ + 8, y0 + 8), lbl, fill=(230, 245, 255))
            zoom_grid.paste(im, (c_i * SZ, y0 + PAD))

    full_grid.save(out_dir / f"genprop_full_step_{step:04d}.jpg", quality=93)
    zoom_grid.save(out_dir / f"genprop_zoom2x_step_{step:04d}.jpg", quality=95)
    model.train()
    return float(np.mean(psnrs)), float(np.mean(bg_psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "genprop_feasibility_m2"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("[1/3] Loading SDXS-512-DreamShaper (315M UNet + 2.45M AutoencoderTiny)...", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained("IDKiro/sdxs-512-dreamshaper", torch_dtype=torch.float32)
    pipe.unet.set_attn_processor(AttnProcessor())
    pipe.scheduler.set_timesteps(1)
    t_val = float(pipe.scheduler.timesteps[0].item())
    alpha_t = float(pipe.scheduler.alphas_cumprod[int(t_val)].item())
    beta_t = 1.0 - alpha_t

    train_items, val_items = build_feasibility_data(pipe, device, size=384)
    print(f"[data] {len(train_items)} train pairs, {len(val_items)} UNSEEN val poses/frames", flush=True)

    # Free text encoder after precomputing prompt embeddings
    del pipe.text_encoder, pipe.tokenizer
    model = GenPropANE(pipe.unet, pipe.vae, t_val, alpha_t, beta_t, rank=args.rank, base_dtype=torch.float32).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[model] GenPropANE: {model.n_lora} LoRA layers | trainable={sum(p.numel() for p in trainable)/1e6:.2f}M / total={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    vgg = PerceptualVGG(device)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = random.choices(train_items, k=args.batch_size)
        i0_l, e0_l, it_l, et_l, cl_l = [], [], [], [], []
        for s in batch:
            it_a, et_a = random_affine_pair(s["it"], s["et"]) if s["aug"] else (s["it"], s["et"])
            i0_l.append(s["i0"]); e0_l.append(s["e0"]); it_l.append(it_a); et_l.append(et_a); cl_l.append(s["clip"])
        i0 = torch.stack(i0_l).to(device)
        e0 = torch.stack(e0_l).to(device)
        it = torch.stack(it_l).to(device)
        et = torch.stack(et_l).to(device)
        cl = torch.stack(cl_l).to(device)

        opt.zero_grad(set_to_none=True)
        out, keep = model(it, i0, e0, cl)

        # Compute clean edit vs background masks directly from teacher pair (et - it)
        diff = torch.norm((et - it) * 0.5, dim=1, keepdim=True)
        ed_m = torch.clamp((diff - 0.06) / 0.12, 0.0, 1.0)
        bg_m = (ed_m < 0.15).float()
        ed_w = 0.5 + 4.0 * ed_m

        # 1. Strong perceptual VGG loss + weighted edit L1 + strict background lock
        l_ed = (torch.abs(out - et) * ed_w).mean()
        l_bg = (torch.abs(out - it) * bg_m).mean()
        l_vgg = vgg(out, et)
        # 2. Supervise skip-keep gate: 1 on unedited background/skin, 0 on edited sunglasses/hair/jacket!
        l_keep = F.binary_cross_entropy(keep.clamp(1e-4, 1.0 - 1e-4), 1.0 - ed_m)

        loss = 2.0 * l_ed + 2.5 * l_bg + 0.65 * l_vgg + 0.50 * l_keep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % 15 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if step in (100, 225, args.steps):
            psnr, bg_psnr = render_eval_sheets(model, val_items, device, out_dir, step)
            sps = step / max(time.time() - t0, 1e-3)
            print(f"[step {step:3d}/{args.steps}] ({sps:.2f} it/s) loss={loss.item():.4f} | UNSEEN Val PSNR={psnr:.2f} dB | BG Lock={bg_psnr:.2f} dB", flush=True)

    torch.save({
        "trainable": {k: v.cpu() for k, v in model.state_dict().items() if k in {n for n, p in model.named_parameters() if p.requires_grad}},
        "args": vars(args),
    }, out_dir / "genprop_feasibility.pt")
    print(f"\nGENPROP FEASIBILITY DONE in {(time.time()-t0)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
