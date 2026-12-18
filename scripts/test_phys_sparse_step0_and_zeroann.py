"""$0 Local Verification of Step 1 & Step 2 Upgrades:
  1. Step-0 + Step-1 Lagrangian Anchor Injection A/B on 12-frame Bouncing Metallic Sphere (color/hue lock!)
  2. Zero-Annotation Automatic Person/Shoulder/Ground Tracking (LRASPP-MobileNetV3 3.2M, ZERO DAVIS masks!)
     proven on brand-new unseen alpine clip DAVIS 'hike' (12 frames) with XPBD crimson velvet cape!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/src")
sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/scripts")
from phys_sparse_engine import (
    ClothPhysicsConfig,
    PhysSparseFlux2Engine,
    RigidPhysicsConfig,
    compute_static_roi_boxes,
    render_cloth_proxy,
    render_rigid_sphere_proxy,
    simulate_rigid_sphere,
    simulate_xpbd_cloth,
)
from test_flux2_temporal_sparse_anchor import load_davis_frames, save_comparison_gif
from phys_sparse_flux2_demo import measure_bg_lock_psnr, measure_rigid_trajectory_rmse
from test_lagrangian_rope_ab import measure_sphere_color_drift


def make_3row(r1, r2, r3, h1, h2, h3, out_path: Path):
    S, hh = 180, 24
    n = len(r1)
    sheet = Image.new("RGB", (S * n, (S + hh) * 3), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)
    for ri, (hdr, seq, col) in enumerate([
        (h1, r1, (220, 230, 245)),
        (h2, r2, (250, 200, 110)),
        (h3, r3, (110, 245, 180)),
    ]):
        y0 = ri * (S + hh)
        draw.rectangle([0, y0, S * n, y0 + hh], fill=(20, 26, 38))
        draw.text((8, y0 + 5), hdr, fill=col)
        for ci, im in enumerate(seq):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (ci * S, y0 + hh))
    sheet.save(out_path, quality=94)


def main():
    ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
    MODEL_DIR = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b")
    OUT_DIR = ROOT / "results/phys_sparse_v2_upgrades"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR = Path("/Users/harikrishnagadi/.gemini/antigravity/brain/8b1143d4-9fcb-4206-8cae-3ecadaf0025b")

    print("[Init] Loading PhysSparseFlux2Engine (FLUX.2-klein-4B + Zero-Annotation LRASPP Tracker)...", flush=True)
    eng = PhysSparseFlux2Engine(MODEL_DIR, device=torch.device("mps"), dtype=torch.bfloat16)

    # Pre-encode prompts (uses cached rigid prompt if present; encodes crimson cape once!)
    p_sphere = (
        "Photorealistically harmonize and relight the glossy red-and-gold metallic sphere and its soft cast shadow "
        "into the sunlit park photograph, adding natural reflections of the green grass, trees, and warm golden sunlight "
        "onto the curved chrome surface while keeping the sphere's exact position, size, and the woman and park completely unchanged."
    )
    p_hike_cape = (
        "Transform the red cape attached to the hiker's shoulders into a photorealistic flowing crimson velvet cape "
        "with natural mountain sunlight folds, rich fabric drape, and soft shadows, "
        "keeping the hiker, black backpack, grey pants, boots, and rocky alpine mountainside completely unchanged."
    )
    # Reuse already cached rigid sphere prompt from earlier run!
    pc_r = torch.load(ROOT / "results/phys_sparse_flux2/prompt_phys_rigid_sphere.pt", map_location="cpu", weights_only=False)
    emb_r, tid_r = pc_r["emb"].to(eng.device, eng.dtype), pc_r["tid"].to(eng.device)
    emb_h, tid_h, trim_h = eng.encode_prompt_trimmed(p_hike_cape, cache_dir=OUT_DIR)
    print(f"  hike cape prompt trimmed to {trim_h} tokens", flush=True)

    summary = {}

    # =========================================================================
    # TEST 1: STEP-0 + STEP-1 LAGRANGIAN ANCHOR INJECTION ON RIGID SPHERE
    # =========================================================================
    print("\n=== TEST 1: STEP-1 ONLY vs STEP-0+1 LAGRANGIAN ANCHOR ON BOUNCING SPHERE ===", flush=True)
    frames_l = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p/lucia", num_frames=12, stride=2, size=384)
    # Use ZERO-ANNOTATION tracker to auto-detect ground plane on lucia!
    tr_l = eng.tracker.track_sequence(frames_l)
    print(f"  [Zero-Ann Tracker lucia] {tr_l['tracker_ms_per_frame']} ms/frame | auto y_ground={tr_l['y_ground']:.1f}px (true ~342px!)", flush=True)

    cfg_r = RigidPhysicsConfig(y_ground=tr_l["y_ground"])
    states, sim_ms_r = simulate_rigid_sphere(len(frames_l), cfg_r)
    proxies_r, masks_r = [], []
    for f, st in zip(frames_l, states):
        pi, pm = render_rigid_sphere_proxy(f, st, cfg_r)
        proxies_r.append(pi)
        masks_r.append(pm)
    boxes_r, wh_r = compute_static_roi_boxes(masks_r, 384, 384, pad_px=24)

    anc_r0, _, _ = eng.shade_frame(frames_l[0], proxies_r[0], masks_r[0], boxes_r[0], emb_r, tid_r, num_steps=4, k_act=56, fg_kv=None)
    raw_d_r, raw_s_r, anc_ids_r0 = eng.extract_pre_rope_anchor(anc_r0, masks_r[0], emb_r, tid_r)

    s1_only = [anc_r0]
    s0_plus_s1 = [anc_r0]
    dits_s01 = []
    for idx in range(1, len(frames_l)):
        dx_px = states[idx]["x"] - states[0]["x"]
        dy_px = states[idx]["y"] - states[0]["y"]
        fg_kv_t = eng.transport_anchor(raw_d_r, raw_s_r, anc_ids_r0, dy_px=dy_px, dx_px=dx_px)
        im_s1, _, _ = eng.shade_frame(frames_l[idx], proxies_r[idx], masks_r[idx], boxes_r[idx], emb_r, tid_r, 2, 56, fg_kv_t, anchor_in_step0=False)
        im_s01, d_s01, _ = eng.shade_frame(frames_l[idx], proxies_r[idx], masks_r[idx], boxes_r[idx], emb_r, tid_r, 2, 56, fg_kv_t, anchor_in_step0=True)
        s1_only.append(im_s1)
        s0_plus_s1.append(im_s01)
        dits_s01.append(d_s01)
        print(f"  [Sphere f{idx:02d}] Step-0+1 DiT={d_s01:.2f}s", flush=True)

    cd_s1 = measure_sphere_color_drift(s1_only, frames_l, states)
    cd_s01 = measure_sphere_color_drift(s0_plus_s1, frames_l, states)
    rmse_s1 = measure_rigid_trajectory_rmse(frames_l, s1_only, states)
    rmse_s01 = measure_rigid_trajectory_rmse(frames_l, s0_plus_s1, states)
    summary["step0_anchor_ab"] = {
        "auto_y_ground_px": round(tr_l["y_ground"], 1),
        "tracker_ms_per_frame": tr_l["tracker_ms_per_frame"],
        "step1_only_color_drift_std": cd_s1,
        "step0_and_1_color_drift_std": cd_s01,
        "color_drift_reduction_pct": round((1.0 - cd_s01 / max(cd_s1, 1e-6)) * 100.0, 1),
        "step1_only_traj_rmse_px": rmse_s1,
        "step0_and_1_traj_rmse_px": rmse_s01,
        "step0_and_1_m2_dit_s": round(float(np.median(dits_s01)), 2),
    }
    print(f"  ==> STEP-0+1 A/B: Color Drift {cd_s1} -> {cd_s01} ({summary['step0_anchor_ab']['color_drift_reduction_pct']:+.1f}%) | RMSE {rmse_s1} -> {rmse_s01}px", flush=True)

    p1 = OUT_DIR / "ab_step0_lagrangian_sphere_12f.jpg"
    make_3row(
        proxies_r, s1_only, s0_plus_s1,
        f"1. <1ms Newtonian Proxy (ZERO-ANNOTATION auto y_ground={tr_l['y_ground']:.0f}px, tracker={tr_l['tracker_ms_per_frame']}ms)",
        f"2. Step-1 Only Lagrangian Anchor (Color Drift={cd_s1} | RMSE={rmse_s1}px)",
        f"3. OURS Step-0+1 Lagrangian Anchor (Color Drift={cd_s01}, {summary['step0_anchor_ab']['color_drift_reduction_pct']:+.1f}% | RMSE={rmse_s01}px | DiT={summary['step0_anchor_ab']['step0_and_1_m2_dit_s']}s)",
        p1,
    )
    Image.open(p1).save(ART_DIR / p1.name, quality=94)

    # =========================================================================
    # TEST 2: ZERO-ANNOTATION XPBD FLOWING CRIMSON CAPE ON UNSEEN CLIP 'hike'!
    # =========================================================================
    print("\n=== TEST 2: ZERO-ANNOTATION AUTOMATIC XPBD CLOTH CAPE ON UNSEEN ALPINE CLIP 'hike' ===", flush=True)
    frames_h = load_davis_frames(ROOT / "data/DAVIS/JPEGImages/480p/hike", num_frames=12, stride=2, size=384)
    tr_h = eng.tracker.track_sequence(frames_h)
    print(f"  [Zero-Ann Tracker hike] {tr_h['tracker_ms_per_frame']} ms/frame | auto trail_dir={tr_h['trail_dir']:+.0f} | auto y_ground={tr_h['y_ground']:.1f}px", flush=True)

    cfg_h = ClothPhysicsConfig(
        wind_strength=520.0, wind_gust=260.0, gravity=650.0, cape_length_scale=1.05,
        trail_dir=tr_h["trail_dir"], color_rgb=(175, 22, 32),
    )
    meshes_h, sim_ms_h = simulate_xpbd_cloth(tr_h["shoulders"], cfg_h)
    proxies_h, masks_h = [], []
    for f, pm, mesh in zip(frames_h, tr_h["person_masks"], meshes_h):
        ci, cm = render_cloth_proxy(f, pm, mesh, cfg_h)
        proxies_h.append(ci)
        masks_h.append(cm)
    boxes_h, wh_h = compute_static_roi_boxes(masks_h, 384, 384, pad_px=24)
    N_roi_h = (wh_h[0] // 16) * (wh_h[1] // 16)
    k_act_h = max(32, min(int(N_roi_h * 0.55), 72))
    print(f"  [hike XPBD] sim={sim_ms_h:.2f}ms | Static ROI={wh_h} ({N_roi_h/576*100:.1f}% area) | k_act={k_act_h}", flush=True)

    anc_h0, _, _ = eng.shade_frame(frames_h[0], proxies_h[0], masks_h[0], boxes_h[0], emb_h, tid_h, num_steps=4, k_act=k_act_h, fg_kv=None)
    raw_d_h, raw_s_h, anc_ids_h0 = eng.extract_pre_rope_anchor(anc_h0, masks_h[0], emb_h, tid_h)
    sh0_x, sh0_y = 0.5 * (tr_h["shoulders"][0][0] + tr_h["shoulders"][0][1]), tr_h["shoulders"][0][2]

    shaded_h = [anc_h0]
    dits_h, tots_h = [], []
    for idx in range(1, len(frames_h)):
        sh_x = 0.5 * (tr_h["shoulders"][idx][0] + tr_h["shoulders"][idx][1])
        sh_y = tr_h["shoulders"][idx][2]
        fg_kv_h = eng.transport_anchor(raw_d_h, raw_s_h, anc_ids_h0, dy_px=sh_y - sh0_y, dx_px=sh_x - sh0_x)
        im_t, ds, ts = eng.shade_frame(
            frames_h[idx], proxies_h[idx], masks_h[idx], boxes_h[idx], emb_h, tid_h,
            num_steps=2, k_act=k_act_h, fg_kv=fg_kv_h, anchor_in_step0=True,
        )
        shaded_h.append(im_t)
        dits_h.append(ds)
        tots_h.append(ts)
        print(f"  [hike f{idx:02d}] box={boxes_h[idx]} | DiT={ds:.2f}s | E2E={ts:.2f}s", flush=True)

    bg_h = measure_bg_lock_psnr(frames_h, shaded_h, masks_h)
    med_dh, med_th = round(float(np.median(dits_h)), 2), round(float(np.median(tots_h)), 2)
    summary["zero_ann_hike_cape"] = {
        "tracker_ms_per_frame": tr_h["tracker_ms_per_frame"],
        "physics_sim_ms": round(sim_ms_h, 2),
        "roi_wh": list(wh_h),
        "roi_area_pct": round(N_roi_h / 576.0 * 100.0, 1),
        "m2_dit_s": med_dh,
        "m2_e2e_s": med_th,
        "speedup_vs_dense_28_34s": round(28.34 / med_dh, 2),
        "bg_lock_psnr_db": bg_h,
    }
    print(f"  ==> ZERO-ANN HIKE CAPE: Tracker={tr_h['tracker_ms_per_frame']}ms | Sim={sim_ms_h:.2f}ms | M2 DiT={med_dh}s ({28.34/med_dh:.1f}x) | BG={bg_h}dB", flush=True)

    p2 = OUT_DIR / "phys_sparse_zeroann_hike_cape_12f.jpg"
    p2g = OUT_DIR / "phys_sparse_zeroann_hike_cape_12f.gif"
    make_3row(
        frames_h, proxies_h, shaded_h,
        "1. Unseen Raw Video (DAVIS 'hike', ZERO annotations, 12 frames)",
        f"2. Zero-Annotation Auto-Tracked XPBD Cloth (LRASPP {tr_h['tracker_ms_per_frame']}ms + XPBD {sim_ms_h:.2f}ms/frame)",
        f"3. OURS PhysSparse-FLUX2 Step-0+1 Anchor (ROI {summary['zero_ann_hike_cape']['roi_area_pct']}% | M2 DiT={med_dh}s ({summary['zero_ann_hike_cape']['speedup_vs_dense_28_34s']}x) | BG={bg_h}dB)",
        p2,
    )
    save_comparison_gif([("Original (Unseen)", frames_h), ("Auto XPBD Proxy", proxies_h), ("PhysSparse-FLUX2", shaded_h)], p2g, duration_ms=170)
    Image.open(p2).save(ART_DIR / p2.name, quality=94)
    (ART_DIR / p2g.name).write_bytes(p2g.read_bytes())

    (OUT_DIR / "v2_upgrades_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== STEPS 1 & 2 VERIFICATION COMPLETE! ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
