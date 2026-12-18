"""Stage 1B: Build clean 15-clip (12 train + 3 held-out val) DAVIS-2017 paired video-edit dataset
locally on Apple M2 using persistent FLUX.2-klein-4B SparseEdit-MPP (~11.5s/frame -> ~13 min total).

Reuses cached outputs if already generated so it's 100% resumable.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
DAVIS_IMG = ROOT / "data" / "DAVIS" / "JPEGImages" / "480p"
DAVIS_ANN = ROOT / "data" / "DAVIS" / "Annotations" / "480p"
DATA_DIR = ROOT / "data" / "flux2_davis_dataset"
DATA_DIR.mkdir(parents=True, exist_ok=True)

IRIS_BIN = "/Volumes/SSD/cpugen/webui/iris_compiled"
FLUX_DIR = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b"
SQ8_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_dit.mx48"
LR_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_sgl19_only.bin"

# Diverse real-world DAVIS-2017 clips: human hair/jackets/dresses + vehicles + animals
CLIPS = [
    # Train split (12 clips)
    ("train", "lucia", "change the woman's dress to a bright red leather jacket"),
    ("train", "hike", "change the hiker's jacket to a bright royal blue jacket"),
    ("train", "india", "change the woman's clothing to a shimmering metallic silver dress"),
    ("train", "dance-twirl", "change the dancer's dress to a sparkling golden dress"),
    ("train", "parkour", "change the man's hoodie to a bright orange jacket"),
    ("train", "judo", "change the fighter's uniform to a dark crimson red uniform"),
    ("train", "stroller", "change the person's coat to a vibrant emerald green coat"),
    ("train", "cat-girl", "change the woman's hair to bright vibrant red hair"),
    ("train", "boxing-fisheye", "change the boxer's shirt to a sleek black and gold athletic jersey"),
    ("train", "car-turn", "change the silver car to a bright yellow sports car"),
    ("train", "bear", "change the brown bear into a white polar bear"),
    ("train", "bus", "change the bus to a bright red double-decker bus"),
    # Held-out Val split (3 clips - NEVER seen during training!)
    ("val", "breakdance-flare", "change the breakdancer's hoodie to a bright blue denim jacket"),
    ("val", "blackswan", "change the black swan into a pure white swan"),
    ("val", "classic-car", "change the classic car to a glossy metallic red vintage car"),
]

FRAME_INDICES = (0, 5, 10, 15, 20)
SIZE = 384


def select_subject_window(seq_name: str, n_frames=5, stride=4):
    """Use DAVIS annotation masks to pick a 5-frame window where the subject is well-framed + fixed square crop box."""
    all_jpgs = sorted((DAVIS_IMG / seq_name).glob("*.jpg"))
    ann_dir = DAVIS_ANN / seq_name
    N = len(all_jpgs)
    best_start, best_score, best_cx = 0, -1.0, None
    max_start = max(0, N - 1 - (n_frames - 1) * stride)
    for st in range(0, max_start + 1, 2):
        idxs = [min(st + k * stride, N - 1) for k in range(n_frames)]
        areas, cxs = [], []
        for idx in idxs:
            ap = ann_dir / (all_jpgs[idx].stem + ".png")
            if ap.exists():
                m = np.asarray(Image.open(ap)) > 0
                if m.ndim == 3:
                    m = m.any(axis=2)
                area = float(m.mean())
                areas.append(area)
                if m.any():
                    xs = np.where(m.any(axis=0))[0]
                    cxs.append(float(xs.mean()) / m.shape[1])
        score = min(areas) if areas else 0.0
        if score > best_score:
            best_score = score
            best_start = st
            best_cx = float(np.mean(cxs)) if cxs else 0.5
    idxs = [min(best_start + k * stride, N - 1) for k in range(n_frames)]
    return all_jpgs, idxs, (best_cx if best_cx is not None else 0.5)


def crop_square_at(im: Image.Image, cx_frac: float, size=384) -> Image.Image:
    w, h = im.size
    side = min(w, h)
    cx = int(round(cx_frac * w))
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = (h - side) // 2
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)


class IrisSparseWorker:
    def __init__(self):
        env = os.environ.copy()
        env.update({
            "IRIS_SQ4": "1",
            "IRIS_DIT_BF16": "0",
            "IRIS_SQ8": "1",
            "IRIS_DIT_SQ8": SQ8_BIN,
            "IRIS_SQ4_KERNEL": "mpp",
            "IRIS_LR_BIN": LR_BIN,
            "IRIS_LR_SGL19": "1",
            "IRIS_TXT_TRIM": "128",
            "IRIS_TROUGH_MODE": "0",
            "IRIS_SPARSE_EDIT": "1",
            "IRIS_SPARSE_START_STEP": "1",
            "IRIS_SPARSE_KV_MODE": "0",
            "IRIS_SPARSE_TOP_PCT": "0",
            "IRIS_SPARSE_ALPHA": "0.25",
            "IRIS_SPARSE_DILATE": "1",
            "IRIS_SPARSE_SNAP": "1",
        })
        self.proc = subprocess.Popen(
            [IRIS_BIN, "-d", FLUX_DIR, "--serve", "--no-license-info"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris_compiled exited on startup")
            if "SERVE READY" in line:
                print("[iris] Persistent FLUX.2 SparseEdit-MPP worker ready!", flush=True)
                break

    def cmd(self, s: str):
        self.proc.stdin.write(s + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris died on cmd: " + s)
            if "SET OK" in line:
                return

    def edit(self, ref_path: Path, prompt: str, out_path: Path, seed=42):
        self.cmd(f"REF {ref_path}")
        clean_p = prompt.replace("\t", " ").replace("\n", " ").strip()
        self.proc.stdin.write(f"{seed}\t4\t{SIZE}\t{SIZE}\t{out_path}\t{clean_p}\n")
        self.proc.stdin.flush()
        t0 = time.time()
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris died mid-edit")
            m = re.search(r"SERVE DONE (\d+) ([0-9.]+)", line)
            if m:
                if int(m.group(1)) != 0:
                    raise RuntimeError(f"Edit failed rc={m.group(1)}")
                return time.time() - t0

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            pass


def main():
    t_start = time.time()
    worker = IrisSparseWorker()
    manifest_clips = []
    done_frames = 0
    total_frames = len(CLIPS) * len(FRAME_INDICES)

    try:
        for split, seq_name, prompt in CLIPS:
            seq_dir = DAVIS_IMG / seq_name
            if not seq_dir.exists():
                print(f"[skip] Missing DAVIS sequence: {seq_name}", flush=True)
                continue
            all_jpgs, frame_idxs, cx_frac = select_subject_window(seq_name, n_frames=len(FRAME_INDICES), stride=4)
            cdir = DATA_DIR / seq_name
            cdir.mkdir(exist_ok=True)

            src_list, ed_list = [], []
            for k, idx in enumerate(frame_idxs):
                sp = cdir / f"src_{k}.png"
                ep = cdir / f"ed_{k}.png"
                if not sp.exists():
                    im = crop_square_at(Image.open(all_jpgs[idx]).convert("RGB"), cx_frac, SIZE)
                    im.save(sp)
                if not ep.exists():
                    dt = worker.edit(sp, prompt, ep, seed=42)
                    done_frames += 1
                    print(f"[{done_frames:2d}/{total_frames}] {split:5s} | {seq_name:17s} f{k} | {dt:4.1f}s | elapsed={(time.time()-t_start)/60:.1f}m", flush=True)
                else:
                    done_frames += 1
                src_list.append(str(sp))
                ed_list.append(str(ep))

            manifest_clips.append({
                "split": split,
                "name": seq_name,
                "prompt": prompt,
                "src": src_list,
                "ed": ed_list,
            })
            # Write incremental manifest after every clip
            (DATA_DIR / "manifest.json").write_text(json.dumps({"size": SIZE, "clips": manifest_clips}, indent=2))
    finally:
        worker.close()

    print(f"\nDATASET COMPLETE: {len(manifest_clips)} clips ({done_frames} frames) in {(time.time()-t_start)/60:.1f} min -> {DATA_DIR}/manifest.json", flush=True)


if __name__ == "__main__":
    main()
