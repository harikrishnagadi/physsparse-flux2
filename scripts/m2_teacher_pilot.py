"""Local Apple M2 Stage 1A Teacher Validation Pilot using persistent iris_compiled --serve (FLUX.2-klein-4B Metal 4 MPP MX48).

Compares on 2 DAVIS-2017 clips (4 frames each, stride 6, 384x384):
  - Teacher A: single-ref [I_t] with SparseEdit-MPP (fast + locked background)
  - Teacher B: dual-ref  [I_t, E_0] (anchor-conditioned consistency)
  - Teacher C: tri-ref   [I_0, E_0, I_t] (visual analogy)

Evaluates temporal warp consistency via RAFT-Small on M2 MPS and saves side-by-side grids.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
DAVIS_IMG = ROOT / "data" / "DAVIS" / "JPEGImages" / "480p"
OUT_DIR = ROOT / "results" / "pilot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IRIS_BIN = "/Volumes/SSD/cpugen/webui/iris_compiled"
FLUX_DIR = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b"
SQ8_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_dit.mx48"
LR_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_sgl19_only.bin"


class IrisTeacher:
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
        })
        self.proc = subprocess.Popen(
            [IRIS_BIN, "-d", FLUX_DIR, "--serve", "--no-license-info"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris_compiled exited during startup")
            if "SERVE READY" in line:
                print("[iris] FLUX.2-klein-4B MPP MX48 ready!", flush=True)
                break

    def cmd(self, s: str):
        self.proc.stdin.write(s + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris worker died on cmd: " + s)
            if "SET OK" in line:
                return

    def edit(self, ref_paths, prompt, out_path, size=384, seed=42, steps=4, sparse=False):
        self.cmd(f"SET IRIS_SPARSE_EDIT={'1' if (sparse and len(ref_paths) == 1) else '0'}")
        if sparse and len(ref_paths) == 1:
            self.cmd("SET IRIS_SPARSE_START_STEP=1")
            self.cmd("SET IRIS_SPARSE_KV_MODE=0")
            self.cmd("SET IRIS_SPARSE_TOP_PCT=0")
            self.cmd("SET IRIS_SPARSE_ALPHA=0.25")
            self.cmd("SET IRIS_SPARSE_DILATE=1")
            self.cmd("SET IRIS_SPARSE_SNAP=1")
        if len(ref_paths) == 1:
            self.cmd(f"REF {ref_paths[0]}")
        else:
            self.cmd("MREF " + "|".join(str(p) for p in ref_paths))
        clean_p = prompt.replace("\t", " ").replace("\n", " ").strip()
        self.proc.stdin.write(f"{seed}\t{steps}\t{size}\t{size}\t{out_path}\t{clean_p}\n")
        self.proc.stdin.flush()
        t0 = time.time()
        while True:
            line = self.proc.stderr.readline()
            if not line:
                raise RuntimeError("iris worker died mid-edit")
            m = re.search(r"SERVE DONE (\d+) ([0-9.]+)", line)
            if m:
                rc = int(m.group(1))
                dt = float(m.group(2))
                if rc != 0:
                    raise RuntimeError(f"Edit failed rc={rc}")
                return dt if dt > 0 else (time.time() - t0)

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            pass


def center_crop_square(im: Image.Image, size=384) -> Image.Image:
    w, h = im.size
    side = min(w, h)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)


def main():
    t_all = time.time()
    teacher = IrisTeacher()
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to("mps").eval()

    def to_raft(im, sz=256):
        a = np.asarray(im.resize((sz, sz), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to("mps")

    @torch.no_grad()
    def warp_l1(src_im, dst_im, src_ed, dst_ed):
        f_d2s = raft(to_raft(dst_im), to_raft(src_im), num_flow_updates=6)[-1]
        f_s2d = raft(to_raft(src_im), to_raft(dst_im), num_flow_updates=6)[-1]
        sz = src_ed.width
        f_up = torch.nn.functional.interpolate(f_d2s, size=(sz, sz), mode="bilinear", align_corners=False) * (sz / 256.0)
        f_rev = torch.nn.functional.interpolate(f_s2d, size=(sz, sz), mode="bilinear", align_corners=False) * (sz / 256.0)
        yy, xx = torch.meshgrid(torch.arange(sz, device="mps", dtype=torch.float32),
                                torch.arange(sz, device="mps", dtype=torch.float32), indexing="ij")
        grid = torch.stack([(xx + f_up[0, 0]) / ((sz - 1) / 2.0) - 1.0,
                            (yy + f_up[0, 1]) / ((sz - 1) / 2.0) - 1.0], dim=-1).unsqueeze(0)
        w_rev = torch.nn.functional.grid_sample(f_rev, grid, mode="bilinear", padding_mode="border", align_corners=True)
        valid = (torch.norm(f_up + w_rev, dim=1, keepdim=True) < 3.0).float()
        t_se = torch.from_numpy(np.asarray(src_ed, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("mps")
        t_de = torch.from_numpy(np.asarray(dst_ed, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("mps")
        w_se = torch.nn.functional.grid_sample(t_se, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return float(((torch.abs(w_se - t_de) * valid).sum() / (valid.sum() * 3.0 + 1e-6)).item())

    cases = [
        ("lucia", "change the woman's gray sweater to a bright red leather jacket"),
        ("car-turn", "change the silver car to a bright yellow sports car"),
    ]
    indices = (0, 6, 12, 18)
    metrics = {}

    try:
        for seq_name, prompt in cases:
            print(f"\n=== DAVIS Clip: {seq_name} | '{prompt}' ===", flush=True)
            cdir = OUT_DIR / seq_name
            cdir.mkdir(exist_ok=True)
            all_jpgs = sorted((DAVIS_IMG / seq_name).glob("*.jpg"))
            src_paths, src_ims = [], []
            for k, idx in enumerate(indices):
                im = center_crop_square(Image.open(all_jpgs[min(idx, len(all_jpgs) - 1)]).convert("RGB"), 384)
                p = cdir / f"src_{k}.png"
                im.save(p)
                src_paths.append(p)
                src_ims.append(im)

            # Keyframe E0 with SparseEdit-MPP
            e0_p = cdir / "e0.png"
            dt0 = teacher.edit([src_paths[0]], prompt, e0_p, size=384, seed=42, sparse=True)
            e0_im = Image.open(e0_p).convert("RGB")
            print(f"  E0 (SparseEdit-MPP): {dt0:.1f}s", flush=True)

            # Teacher A: single-ref [I_t] with SparseEdit-MPP
            seq_A = [e0_im]
            tA = []
            for k in range(1, len(indices)):
                op = cdir / f"A_{k}.png"
                tA.append(teacher.edit([src_paths[k]], prompt, op, size=384, seed=42, sparse=True))
                seq_A.append(Image.open(op).convert("RGB"))
            print(f"  Teacher A [I_t] SparseEdit avg: {np.mean(tA):.1f}s/frame", flush=True)

            # Teacher B: dual-ref [I_t, E_0]
            p_B = f"Edit image 1 to have the exact same edited object appearance as image 2, keeping image 1's pose and background unchanged: {prompt}"
            seq_B = [e0_im]
            tB = []
            for k in range(1, len(indices)):
                op = cdir / f"B_{k}.png"
                tB.append(teacher.edit([src_paths[k], e0_p], p_B, op, size=384, seed=42, sparse=False))
                seq_B.append(Image.open(op).convert("RGB"))
            print(f"  Teacher B [I_t, E_0] dual-ref avg: {np.mean(tB):.1f}s/frame", flush=True)

            clip_m = {}
            for name, seq in [("A_single_sparse", seq_A), ("B_dual_It_E0", seq_B)]:
                cw = [warp_l1(src_ims[i], src_ims[i + 1], seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
                kw = [warp_l1(src_ims[0], src_ims[i], seq[0], seq[i]) for i in range(1, len(seq))]
                clip_m[name] = {"consec_warp_l1": round(float(np.mean(cw)), 5), "kf_warp_l1": round(float(np.mean(kw)), 5)}
                print(f"  {name:16s}: consec_warp_L1={clip_m[name]['consec_warp_l1']:.4f} | kf_warp_L1={clip_m[name]['kf_warp_l1']:.4f}", flush=True)
            metrics[seq_name] = clip_m

            SZ, PAD = 288, 28
            grid = Image.new("RGB", (SZ * 4, (SZ + PAD) * 3), (14, 17, 24))
            draw = ImageDraw.Draw(grid)
            for r_i, (lbl, seq) in enumerate([
                (f"Source ({seq_name}, t=0,6,12,18)", src_ims),
                (f"Teacher A: [I_t] SparseEdit-MPP (warp={clip_m['A_single_sparse']['consec_warp_l1']:.4f}, {np.mean(tA):.1f}s/f)", seq_A),
                (f"Teacher B: [I_t, E_0] Dual-Ref (warp={clip_m['B_dual_It_E0']['consec_warp_l1']:.4f}, {np.mean(tB):.1f}s/f)", seq_B),
            ]):
                y0 = r_i * (SZ + PAD)
                draw.text((8, y0 + 6), lbl, fill=(225, 245, 255))
                for c_i, im_f in enumerate(seq):
                    grid.paste(im_f.resize((SZ, SZ), Image.LANCZOS), (c_i * SZ, y0 + PAD))
            grid.save(OUT_DIR / f"pilot_{seq_name}.jpg", quality=92)
    finally:
        teacher.close()

    with open(OUT_DIR / "pilot_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nALL DONE in {time.time()-t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
