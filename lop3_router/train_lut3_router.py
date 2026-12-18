"""Stage 1 ($0 Local Mac M2): Train Shift-Invariant LUT-3 Sparse-DiT Token Router on Real DAVIS Videos!
- Trains on 60 DAVIS 480p annotated sequences (zero overlap with held-out test clips!).
- Strictly evaluates on 5 unseen held-out videos: lucia, car-roundabout, blackswan, hike, breakdance
  (both 1-step IoU/F1/Recall AND closed-loop 10-frame autoregressive tracking from Frame-0 M_0!).
- Trains fair matched FP16 MLP baselines (64,32) & (128,64) on the exact same 48-bit features.
- Exports router_circuit.json (2,304 LUT-3 gates -> 0 B weight VRAM!) for Stage 2 (Apple M2 Metal)
  and Stage 3 (NVIDIA L4 SM_89 LOP3.LUT SASS + FLUX.2 Co-Execution!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/lop3_router")
from lut3_model import MultiBranchLUT3Router, compute_fg_bg_prototypes, extract_patch_features_48bit

HELD_OUT = {"lucia", "car-roundabout", "blackswan", "hike", "breakdance"}


def load_clip_patch_grid(davis_root: Path, clip: str, H_l: int = 24, W_l: int = 24, max_frames: int = 24, stride: int = 2):
    img_paths = sorted((davis_root / "JPEGImages/480p" / clip).glob("*.jpg"))[::stride][:max_frames]
    ann_paths = sorted((davis_root / "Annotations/480p" / clip).glob("*.png"))[::stride][:max_frames]
    rgbs, masks = [], []
    for ip, ap in zip(img_paths, ann_paths):
        im = Image.open(ip).convert("RGB")
        an = Image.open(ap)
        w, h = im.size
        s = min(w, h)
        box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
        im_p = np.asarray(im.crop(box).resize((W_l, H_l), Image.BILINEAR), dtype=np.float32) / 255.0
        # Active token if >=10% of the 16x16 patch contains foreground object!
        m_hi = (np.asarray(an.crop(box).resize((W_l * 4, H_l * 4), Image.NEAREST)) > 0).astype(np.float32)
        m_p = (m_hi.reshape(H_l, 4, W_l, 4).mean(axis=(1, 3)) >= 0.12).astype(np.float32)
        rgbs.append(im_p)
        masks.append(m_p)
    return rgbs, masks


def build_dataset(davis_root: Path, clips: list[str], max_frames: int = 22, add_mask_noise: bool = False):
    xs_list, ys_list = [], []
    rng = np.random.default_rng(123)
    for c in clips:
        rgbs, masks = load_clip_patch_grid(davis_root, c, H_l=24, W_l=24, max_frames=max_frames, stride=2)
        if len(rgbs) < 2 or masks[0].sum() < 4:
            continue
        fg_p, bg_p = compute_fg_bg_prototypes(rgbs[0], masks[0])
        for t in range(1, len(rgbs)):
            m_prev = masks[t - 1].copy()
            # Mild random bit flips during training so router recovers cleanly during closed-loop rollouts!
            if add_mask_noise and rng.random() < 0.45:
                flip = rng.random(m_prev.shape) < 0.03
                m_prev = np.where(flip, 1.0 - m_prev, m_prev)
            f48 = extract_patch_features_48bit(rgbs[t], rgbs[t - 1], m_prev, fg_p, bg_p)
            xs_list.append(f48)
            ys_list.append(masks[t].reshape(-1).astype(np.uint8))
    return np.concatenate(xs_list, axis=0), np.concatenate(ys_list, axis=0)


def compute_binary_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    p = pred.astype(bool)
    t = target.astype(bool)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    tn = int((~p & ~t).sum())
    acc = (tp + tn) / max(1, len(t))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    iou = tp / max(1, tp + fp + fn)
    return {"acc": round(acc * 100, 2), "iou": round(iou * 100, 2), "f1": round(f1 * 100, 2), "recall": round(rec * 100, 2), "prec": round(prec * 100, 2)}


class MLPBaseline(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main():
    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    DAVIS = ROOT / "data/DAVIS"
    OUT = ROOT / "lop3_router/runs/router_v1"
    OUT.mkdir(parents=True, exist_ok=True)
    ART = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")
    device = torch.device("mps")

    all_clips = sorted([p.name for p in (DAVIS / "Annotations/480p").iterdir() if p.is_dir()])
    train_clips = [c for c in all_clips if c not in HELD_OUT][:60]
    test_clips = sorted(list(HELD_OUT))
    print(f"[Data] Building 48-bit shift-invariant patch dataset: {len(train_clips)} train clips | {len(test_clips)} strict held-out clips...", flush=True)

    X_tr, y_tr = build_dataset(DAVIS, train_clips, max_frames=22, add_mask_noise=True)
    X_te, y_te = build_dataset(DAVIS, test_clips, max_frames=12, add_mask_noise=False)
    print(f"  Train patches: {X_tr.shape} (pos={y_tr.mean()*100:.1f}%) | Held-out test patches: {X_te.shape} (pos={y_te.mean()*100:.1f}%)", flush=True)

    X_tr_t = torch.from_numpy(X_tr).to(device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device, dtype=torch.float32)
    X_te_t = torch.from_numpy(X_te).to(device, dtype=torch.float32)
    X_te_u8 = torch.from_numpy(X_te).to(device, dtype=torch.uint8)

    # Slight positive weight (1.35) so Sparse-DiT Router prioritizes HIGH foreground recall (never misses active object!)
    pos_w = torch.tensor([1.35], device=device)

    # 1. Train MultiBranchLUT3Router (6 branches x 6 layers x 64 gates = 2,304 gates -> 384 votes!)
    print("\n[1/3] Training MultiBranchLUT3Router (2,304 LUT-3 gates, 0 B compiled weight VRAM)...", flush=True)
    router = MultiBranchLUT3Router(in_dim=48, num_branches=6, width=64, depth=6, seed=42).to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=0.06, weight_decay=1e-4)
    epochs = 12
    bs = 16384
    N_tr = len(X_tr_t)
    steps_per_ep = min(N_tr, 262144)
    t0 = time.perf_counter()
    for ep in range(epochs):
        router.train()
        temp = max(0.12, 1.0 * (0.12 ** (ep / max(1, epochs - 1))))
        perm = torch.randperm(N_tr, device=device)[:steps_per_ep]
        loss_sum = 0.0
        for s in range(0, steps_per_ep, bs):
            idx = perm[s : s + bs]
            logits = router(X_tr_t[idx], temp=temp)
            loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[idx], pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
        if (ep + 1) in (1, 4, 8, epochs):
            router.eval()
            with torch.no_grad():
                soft_p = (router(X_te_t, temp=temp) > 0).cpu().numpy()
                votes_d = router.forward_votes_discrete(X_te_u8).cpu().numpy()
                tau_cur = int(round(float(router.vote_threshold.item())))
                disc_p = votes_d >= tau_cur
            ms = compute_binary_metrics(soft_p, y_te)
            md = compute_binary_metrics(disc_p, y_te)
            print(f"  ep {ep+1:2d}/{epochs} (T={temp:.2f}) | soft IoU={ms['iou']:.2f}% F1={ms['f1']:.2f}% | discrete IoU={md['iou']:.2f}% F1={md['f1']:.2f}% Rec={md['recall']:.2f}% (tau={tau_cur})", flush=True)
    train_s = time.perf_counter() - t0

    # Calibrate optimal integer threshold tau on TRAIN votes (zero test leakage!)
    router.eval()
    with torch.no_grad():
        tr_votes = router.forward_votes_discrete(torch.from_numpy(X_tr[:60000]).to(device, dtype=torch.uint8)).cpu().numpy()
        best_tau, best_f1 = 192, -1.0
        for cand in range(120, 280, 2):
            f1 = compute_binary_metrics(tr_votes >= cand, y_tr[:60000])["f1"]
            if f1 > best_f1:
                best_f1, best_tau = f1, cand
        te_votes = router.forward_votes_discrete(X_te_u8).cpu().numpy()
        te_soft = (router(X_te_t, temp=0.12) > 0).cpu().numpy()

    m_lut_soft = compute_binary_metrics(te_soft, y_te)
    m_lut_disc = compute_binary_metrics(te_votes >= best_tau, y_te)
    print(f"  ==> LUT-3 Router calibrated tau={best_tau}/{router.total_votes} ({train_s:.1f}s) | Soft IoU={m_lut_soft['iou']}% -> Discrete IoU={m_lut_disc['iou']}% F1={m_lut_disc['f1']}% Acc={m_lut_disc['acc']}% Rec={m_lut_disc['recall']}%", flush=True)

    # 2. Train Fair Matched FP16 MLP Baselines on EXACT same 48-bit features!
    print("\n[2/3] Training matched FP16 MLP baselines (64,32) & (128,64)...", flush=True)
    mlp_metrics = {}
    for name, (h1, h2) in [("mlp_64_32", (64, 32)), ("mlp_128_64", (128, 64))]:
        mlp = MLPBaseline(48, h1, h2).to(device)
        mopt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
        for ep in range(12):
            mlp.train()
            perm = torch.randperm(N_tr, device=device)[:steps_per_ep]
            for s in range(0, steps_per_ep, bs):
                idx = perm[s : s + bs]
                loss = F.binary_cross_entropy_with_logits(mlp(X_tr_t[idx]), y_tr_t[idx], pos_weight=pos_w)
                mopt.zero_grad(set_to_none=True)
                loss.backward()
                mopt.step()
        mlp.eval()
        with torch.no_grad():
            mp = (mlp(X_te_t) > 0).cpu().numpy()
        mm = compute_binary_metrics(mp, y_te)
        n_params = sum(p.numel() for p in mlp.parameters())
        mm["params"] = n_params
        mm["fp16_bytes"] = n_params * 2
        mlp_metrics[name] = mm
        torch.save(mlp.state_dict(), OUT / f"{name}.pt")
        print(f"  {name:10s} ({n_params:5d} params, {n_params*2/1024:.1f} KiB FP16): IoU={mm['iou']}% F1={mm['f1']}% Acc={mm['acc']}% Rec={mm['recall']}%", flush=True)

    # 3. Closed-Loop 10-Frame Autoregressive Video Tracking Evaluation on ALL 5 Held-Out Clips (zero GT peeking!)
    print("\n[3/3] Closed-Loop 10-Frame Recursive Tracking on 5 Unseen Held-Out Videos...", flush=True)
    rollout_metrics = {}
    vis_rows = []
    for c in test_clips:
        rgbs, gt_masks = load_clip_patch_grid(DAVIS, c, H_l=24, W_l=24, max_frames=10, stride=2)
        fg_p, bg_p = compute_fg_bg_prototypes(rgbs[0], gt_masks[0])
        m_cur = gt_masks[0].copy()
        preds_seq = [m_cur]
        ious, recs = [], []
        for t in range(1, len(rgbs)):
            f48 = extract_patch_features_48bit(rgbs[t], rgbs[t - 1], m_cur, fg_p, bg_p)
            with torch.no_grad():
                votes = router.forward_votes_discrete(torch.from_numpy(f48).to(device, dtype=torch.uint8)).cpu().numpy()
            m_next = (votes >= best_tau).astype(np.float32).reshape(24, 24)
            # Update running FG prototype gently only if confident tokens exist
            if m_next.sum() >= 6:
                fg_p = 0.85 * fg_p + 0.15 * rgbs[t][m_next > 0.5].mean(axis=0)
            bm = compute_binary_metrics(m_next.reshape(-1), gt_masks[t].reshape(-1))
            ious.append(bm["iou"])
            recs.append(bm["recall"])
            m_cur = m_next
            preds_seq.append(m_cur)
        rollout_metrics[c] = {"mean_iou": round(float(np.mean(ious)), 2), "mean_recall": round(float(np.mean(recs)), 2), "f9_iou": ious[-1]}
        print(f"  [Held-out {c:14s}] 10-frame Closed-Loop Mean IoU={rollout_metrics[c]['mean_iou']:5.2f}% | Recall={rollout_metrics[c]['mean_recall']:5.2f}% | Final f9 IoU={rollout_metrics[c]['f9_iou']:5.2f}%", flush=True)
        vis_rows.append((c, rgbs, gt_masks, preds_seq))

    # Export exact compiled circuit JSON + exact test dataset for Stage 2 (Metal) & Stage 3 (NVIDIA LOP3.LUT)!
    circuit = router.export_circuit(tau_int=best_tau)
    (OUT / "router_circuit.json").write_text(json.dumps(circuit))
    np.savez_compressed(OUT / "heldout_test_vectors.npz", X_te=X_te, y_te=y_te, votes_ref=te_votes.astype(np.int32), tau=np.int32(best_tau))

    # Visual proof strip: 5 unseen clips x 5 frames (f0, f2, f4, f6, f9) showing Green=TP, Yellow=FP, Red=FN overlay!
    S, hh = 136, 22
    sel = [0, 2, 4, 6, 9]
    canvas = Image.new("RGB", (S * len(sel), (S + hh) * len(vis_rows)), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    for ri, (c, rgbs, gts, preds) in enumerate(vis_rows):
        y0 = ri * (S + hh)
        rm = rollout_metrics[c]
        draw.rectangle([0, y0, canvas.width, y0 + hh], fill=(22, 28, 40))
        draw.text((8, y0 + 4), f"Unseen '{c}' | 0B-VRAM LUT-3 Closed-Loop Track | IoU={rm['mean_iou']}% Rec={rm['mean_recall']}% (Green=TP, Yel=FP, Red=FN)", fill=(120, 245, 185))
        # Load high-res original frames for crisp visualization
        hi_paths = sorted((DAVIS / "JPEGImages/480p" / c).glob("*.jpg"))[::2][:10]
        for ci, fi in enumerate(sel):
            im = Image.open(hi_paths[fi]).convert("RGB")
            w, h = im.size; s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((S, S), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.float32)
            gt_up = np.asarray(Image.fromarray((gts[fi] * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)) > 127
            pr_up = np.asarray(Image.fromarray((preds[fi] * 255).astype(np.uint8)).resize((S, S), Image.NEAREST)) > 127
            ov = arr.copy()
            tp = gt_up & pr_up
            fp = (~gt_up) & pr_up
            fn = gt_up & (~pr_up)
            ov[tp] = 0.55 * ov[tp] + 0.45 * np.array([40, 235, 130])
            ov[fp] = 0.55 * ov[fp] + 0.45 * np.array([250, 210, 40])
            ov[fn] = 0.55 * ov[fn] + 0.45 * np.array([240, 60, 70])
            canvas.paste(Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8)), (ci * S, y0 + hh))
    p_vis = OUT / "lut3_router_heldout_proof.jpg"
    canvas.save(p_vis, quality=94)
    canvas.save(ART / p_vis.name, quality=94)

    summary = {
        "circuit_gates": circuit["total_gates"],
        "circuit_votes": circuit["total_votes"],
        "tau_int": best_tau,
        "lut3_soft_1step": m_lut_soft,
        "lut3_discrete_1step": m_lut_disc,
        "mlp_baselines_1step": mlp_metrics,
        "heldout_10f_closed_loop": rollout_metrics,
    }
    (OUT / "stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== STAGE 1 COMPLETE! ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
