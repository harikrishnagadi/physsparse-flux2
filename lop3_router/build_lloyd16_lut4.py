"""Ultra-fast (<25s, <0.5 GB RAM) streaming builder for Trained Per-Layer Lloyd-Max LUT-16 + Rank-32 SVD (LT4\\x01).
Reuses the exact precomputed Rank-32 SVD factors (L1, L2) from flux_klein_4b_dit.nf4, streams each weight tensor
one-by-one from diffusion_pytorch_model.safetensors, trains an optimal per-layer 16-entry Lloyd-Max codebook
on R = W - L1 @ L2, and writes flux_klein_4b_lloyd16.lut4.
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import sys
sys.path.insert(0, "/Volumes/SSD/cpugen/keyprop-edge/lop3_router")
from metal_lut4_linear import NF4_LEVELS, fit_lloyd_max_lut16


def main():
    ST_PATH = Path("/Volumes/SSD/cpugen/iris.c/flux-klein-4b/transformer/diffusion_pytorch_model.safetensors")
    NF4_PATH = Path("/Volumes/SSD/cpugen/webui/flux_klein_4b_dit.nf4")
    OUT_PATH = Path("/Volumes/SSD/cpugen/keyprop-edge/lop3_router/runs/router_v1/flux_klein_4b_lloyd16.lut4")
    STATS_PATH = Path("/Volumes/SSD/cpugen/keyprop-edge/lop3_router/runs/router_v1/lloyd16_build_stats.json")
    device = torch.device("mps")
    nf4_c = torch.tensor(NF4_LEVELS, device=device, dtype=torch.float32)

    t0 = time.time()
    errs_nf4, errs_lloyd = [], []
    with safe_open(str(ST_PATH), framework="pt", device="cpu") as st, \
         open(NF4_PATH, "rb") as fin, \
         open(OUT_PATH, "wb") as fout:
        magic = fin.read(4)
        assert magic == b"NF4\x01"
        n_layers = struct.unpack("<I", fin.read(4))[0]
        fout.write(b"LT4\x01")
        fout.write(struct.pack("<I", n_layers))

        for i in range(n_layers):
            nlen = struct.unpack("<I", fin.read(4))[0]
            wname = fin.read(nlen).decode()
            out_f, in_f, rank, gs, has_bias = struct.unpack("<IIIII", fin.read(20))
            _ = fin.read(out_f * (in_f // 2))         # old NF4 qw
            _ = fin.read(out_f * (in_f // gs) * 2)    # old NF4 scales
            inv_sm = fin.read(in_f * 2)               # inv_smooth
            l1_bytes = fin.read(out_f * rank * 2)
            l2_bytes = fin.read(rank * in_f * 2)
            bias_bytes = fin.read(out_f * 2) if has_bias else b""

            l1 = torch.from_numpy(np.frombuffer(l1_bytes, dtype=np.float16).reshape(out_f, rank).copy()).to(device)
            l2 = torch.from_numpy(np.frombuffer(l2_bytes, dtype=np.float16).reshape(rank, in_f).copy()).to(device)
            W = st.get_tensor(wname).to(device=device, dtype=torch.float32)
            R = W - l1.float() @ l2.float()
            ng = in_f // gs
            Rg = R.view(out_f, ng, gs)
            amax = Rg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
            scales_f16 = amax.to(torch.float16)
            scales_f32 = scales_f16.float()
            Rn = (Rg / scales_f32).clamp(-1.0, 1.0).contiguous()

            w_norm = float(torch.linalg.norm(W)) + 1e-12
            idx_nf4 = torch.bucketize(Rn, 0.5 * (nf4_c[:-1] + nf4_c[1:]))
            err_nf4 = float(torch.linalg.norm(Rg - nf4_c[idx_nf4] * scales_f32)) / w_norm

            lut_f16 = fit_lloyd_max_lut16(Rn, init_lut=nf4_c, n_iters=15)
            lut_f32 = lut_f16.float()
            idx_tr = torch.bucketize(Rn, 0.5 * (lut_f32[:-1] + lut_f32[1:])).to(torch.uint8)
            err_tr = float(torch.linalg.norm(Rg - lut_f32[idx_tr.long()] * scales_f32)) / w_norm

            errs_nf4.append(err_nf4)
            errs_lloyd.append(err_tr)

            idx_flat = idx_tr.view(out_f, in_f // 2, 2)
            qw = (idx_flat[:, :, 0] | (idx_flat[:, :, 1] << 4)).contiguous().cpu().numpy()
            sc_np = scales_f16.squeeze(-1).contiguous().cpu().numpy()
            lut_np = lut_f16.contiguous().cpu().numpy()

            nb = wname.encode()
            fout.write(struct.pack("<I", len(nb)))
            fout.write(nb)
            fout.write(struct.pack("<IIIII", out_f, in_f, rank, gs, has_bias))
            fout.write(lut_np.tobytes())
            fout.write(qw.tobytes())
            fout.write(sc_np.tobytes())
            fout.write(inv_sm)
            fout.write(l1_bytes)
            fout.write(l2_bytes)
            if has_bias:
                fout.write(bias_bytes)

            del W, R, Rg, Rn, l1, l2, idx_nf4, idx_tr
            if (i + 1) % 25 == 0 or i + 1 == n_layers:
                torch.mps.empty_cache()
                print(
                    f"  [{i+1:3d}/{n_layers}] NF4={np.mean(errs_nf4):.5f} -> "
                    f"Trained Lloyd-Max LUT-16={np.mean(errs_lloyd):.5f} "
                    f"({(1 - np.mean(errs_lloyd)/np.mean(errs_nf4))*100:+.2f}%) | {time.time()-t0:.1f}s",
                    flush=True,
                )

    stats = {
        "out_path": str(OUT_PATH),
        "size_gb": round(OUT_PATH.stat().st_size / (1024 ** 3), 3),
        "n_layers": n_layers,
        "mean_rel_err_nf4_svd32": round(float(np.mean(errs_nf4)), 5),
        "mean_rel_err_lloyd16_svd32": round(float(np.mean(errs_lloyd)), 5),
        "err_reduction_pct": round((1.0 - float(np.mean(errs_lloyd)) / float(np.mean(errs_nf4))) * 100.0, 2),
        "build_time_s": round(time.time() - t0, 1),
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2))
    print("DONE ->", stats, flush=True)


if __name__ == "__main__":
    main()
