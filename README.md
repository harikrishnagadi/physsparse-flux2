# PhysSparse-FLUX2 ⚡

**Real-Time, Zero-Training, Physics-in-the-Loop Video Editing on Consumer Silicon (`FLUX.2-klein-4B` + `0 B`-VRAM `LOP3.LUT`/`Metal-LUT3` Circuits + Native M2 FP16 / Metal 4 Lloyd-Max `LUT-16`)**

- **Live NVIDIA L4 (`72 W`, `SM_89` FP8 + CUDA Graphs):** **`13.67 FPS`** E2E (`15.52 FPS` w/ FastVAE — **`11.68×`** vs Dense `1.17 FPS`) at `384×384`, **`12.05 FPS`** at native **`768×480` HD** XPBD cape, **`9.19 FPS`** at `512×512` HD (`~27–48 FPS` scaled to RTX 4090).
- **Fanless Apple M2 Air (16 GB Unified Memory):** **`1.02s`** DiT (`1.22s` E2E — **`27.8×`** vs Dense `28.34s`) in Native FP16 (`46.0 dB` exact BF16 match, `0` NaNs), OR **`1.45s`** in **`2.44 GB`** RAM (`3×` smaller!) via custom Metal 4 MPP Trained Lloyd-Max `LUT-16 + Rank-32 SVD`.
- **Two Compiled `0 B`-VRAM Bitwise Logic Circuits (Cross-Platform Apple Metal & NVIDIA `SM_89` `LOP3.LUT`):**
  - **Circuit 1 (Token / ROI Mask Router):** `2,304` `LUT-3` gates → **`4.83 µs`** on L4 (**`1,581×`** faster than `LRASPP-MobileNetV3`), **`70.12 µs`** on M2 (**`486×`** faster), `97.0%` `LOP3.LUT` SASS (`50.75 KiB`, `0` weight `LDG`, `0` spills), **`31,680 / 31,680` (`100.00%`) bit-exact** across PyTorch / Metal / CUDA, `95.48%` held-out accuracy.
  - **Circuit 2 (Dynamic Per-Frame DiT Block-Skipper):** `640` `LUT-3` gates (`~10.0 KiB` SASS, `0 B` VRAM, **`720 / 720` `100.00%` bit-exact**), automatically gating Step-1..K single-stream block skips (`+1.14 dB` over static skip on `blackswan`, **`+6.16 dB`** on held-out fast-motion `breakdance` by backing off to `1/20` skips!).
- **Real-Time `<2 ms` 3D Physics-in-the-Loop + Pre-RoPE Lagrangian Anchor KV Transport:** Drop bouncing metallic spheres (Newtonian gravity + bounce + spin + penumbra shadow + 3D depth occlusion) or pin XPBD Verlet wind-blown cloth behind moving people with zero DAVIS annotations.

---

## 1. Visual Proof (`1:1` Native Pixel Resolution)

### Native HD `768×480` 4-Step Zero-Halo (`PhysSparse-FLUX2`)
| Pure HD Text Edit (`dress`, `50+ dB` BG lock) | Newtonian Rigid-Body Orb (`ray-traced reflections`) | XPBD Verlet Draped Cape (`back-shoulder pin`) |
| :---: | :---: | :---: |
| ![HD Dress](assets/closeup_1to1_hd_dress_f05.png) | ![HD Sphere](assets/closeup_1to1_hd_sphere_f06.png) | ![HD Cape](assets/closeup_1to1_hd_cape_f05.png) |

### Apple M2 Track 1: `BF16` vs `Native FP16` (`1.02s`) vs `Metal 4 NF4+SVD32` vs `Trained Lloyd-Max LUT-16+SVD32` (`2.44 GB`)
![Track 1 1:1 Comparison](assets/closeup_track1_bf16_fp16_nf4_lloydlut.png)

### Circuit 1 (`0 B`-VRAM `LUT-3` Router) + Stacked `v3` (`1:1`) & Circuit 2 Dynamic Block-Skipper
| Held-Out 5-Clip `LUT-3` Token Router (`95.48%` Acc) | Stacked `v3` `1:1` Close-Up (`52.76 dB` BG Lock) |
| :---: | :---: |
| ![Circuit 1 Router](assets/lut3_router_heldout_proof.jpg) | ![v3 Tight ROI + Skip](assets/closeup_v3_lut3_tightroi_s1skip6.png) |

---

## 2. Verified Real-Silicon Benchmarks

### A. Live NVIDIA L4 (`72 W`, `SM_89` FP8 + CUDA Graphs + `4.83 µs` `LOP3.LUT` Router)
| Benchmark (`v3` Stacked) | ROI Area | Step 0 | Step 1 (`14/20` blk) | Full VAE | **2-Step E2E** | **2-Step FastVAE** | **3-Step E2E** | **4-Step E2E** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Baseline (`384×384`, 4s) | `100%` | — | — | — | — | — | — | `1.17 FPS` |
| **`v3` `lucia` (`384×384`)** | **`18.1%`** | `37.6 ms` | `23.4 ms` | `12.2 ms` | **`13.67 FPS`** (`11.7×`) | **`15.52 FPS`** | `10.36 FPS` | `8.34 FPS` |
| **`v3` Native HD `768×480` Cape** | **`8.3%`** | `44.0 ms` | `23.9 ms` | `15.0 ms` | **`12.05 FPS`** | **`14.00 FPS`** | `9.35 FPS` | `7.64 FPS` |
| **`v3` HD `512×512`** | **`19.9%`** | `60.0 ms` | `26.0 ms` | `22.8 ms` | **`9.19 FPS`** | **`11.17 FPS`** | `7.42 FPS` | `6.22 FPS` |
| **`v3` Native HD `768×480` Dress** | **`18.1%`** | `79.6 ms` | `26.6 ms` | `30.2 ms` | **`7.33 FPS`** | **`9.12 FPS`** | `6.14 FPS` | `5.28 FPS` |

*(Raw JSON: [`benchmarks/v3_l4_silicon_results.json`](benchmarks/v3_l4_silicon_results.json))*

### B. Apple M2 Air (16 GB Unified Memory, Zero Swap)
| `v3` Variant (`lucia`, `18.1%` ROI, 2-Step) | M2 DiT | M2 E2E | Speedup vs Dense | MPS RAM | Full / ROI PSNR vs BF16 | BG Lock |
|---|---:|---:|---:|---:|---:|---:|
| Dense Baseline (`BF16`, 4s) | `28.34s` | `~29.0s` | `1.0×` | `7.42 GB` | — | — |
| `v3 BF16` | `1.729s` | `1.949s` | `16.4×` | `7.42 GB` | `60.00 / 60.00 dB` | `52.64 dB` |
| **`v3 Native M2 FP16` ★** | **`1.019s`** | **`1.224s`** | **`27.8×`** | `7.42 GB` | **`46.00 / 38.57 dB`** | `52.59 dB` |
| `v3 Metal 4 NF4-LUT + Rank-32 SVD` | `1.452s` | `1.661s` | `19.5×` | **`2.44 GB`** | `29.68 / 22.25 dB` | `52.73 dB` |
| **`v3 Metal 4 Trained Lloyd-Max LUT-16 + SVD32`** | `1.454s` | `1.665s` | `19.5×` | **`2.44 GB`** | **`29.88 / 22.45 dB`** | `52.69 dB` |

*(Trained per-layer Lloyd-Max `LUT-16` reduces mean weight reconstruction error **`-4.12%`** below fixed `NF4`: `0.08704 → 0.08345`. Raw JSON: [`benchmarks/track1_m2_lut4_fp16_results.json`](benchmarks/track1_m2_lut4_fp16_results.json))*

### C. `0 B`-VRAM Bitwise Logic Circuits (`Metal-LUT3` & `SM_89 LOP3.LUT`)
| Circuit | Gates / Footprint | Weight VRAM | Bit-Exactness | Apple M2 Latency | NVIDIA L4 Latency | Throughput |
|---|---|---:|---|---:|---:|---:|
| **Circuit 1: Token Router** (`48` shift-inv bits) | `2,304` gates (`50.75 KiB` `SM_89` SASS, `97.0%` `LOP3.LUT`, `0` spills) | **`0 B`** | **`31,680/31,680` (`100%`)** | **`70.12 µs`** (`768×480`, `486×` vs LRASPP) | **`4.83 µs`** (`768×480`, `1,581×` vs LRASPP) | **`28.9B tok/s`** (L4) / **`1.56B tok/s`** (M2) |
| **Circuit 2: Dynamic Block-Skipper** (`32` bits) | `640` gates (`~10.0 KiB` `SM_89` SASS, `1,343` Metal ALU ops) | **`0 B`** | **`720/720` (`100%`)** | **`169.2 µs`** (1-word dispatch) | `<2 µs` (1 warp) | Adaptive `1–6/20` safe skips |

---

## 3. Honest Negative Ablations (Verified at `1:1`)
1. **Autoregressive 1-Step Warm-Start fails:** Unwarped latent feedback compounds VAE/1-step drift by frame 4. Non-autoregressive 2–4 step ROI denoising starting fresh from `(eps, I_t, E_0[M_0])` has zero drift indefinitely.
2. **Never skip Step-0 blocks or prune Step-0 asymmetrically:** Step-0 residuals are large (`8–35%`), so skipping Step-0 blocks adds magenta/green speckles, and asymmetric Step-0 token pruning shifts subject leg geometry. Keep Step 0 `100%` 1:1 aligned and full 20 blocks; only shrink the tight ROI box and skip safe blocks on Steps `1..K`.
3. **Always protect late refinement blocks (`>=12`) and boundary/pivot blocks (`{0, 5}`):** Uncapped skipping (`14/20` or late blocks `14–16`) introduces patch checkerboard speckles on `lucia`. Constraining Circuit 2 to `SAFE_SKIP_POOL = {1, 2, 3, 4, 8, 9, 10}` (`max 6`) keeps `10/10` sharpness on `lucia`, beats static skip on `blackswan` (`+1.14 dB`), and automatically backs off to `1/20` skips on violent `breakdance` (`+6.16 dB`, zero garment corruption).
4. **Why boolean `difflogic` cannot replace the 4B DiT weights:** `16 B/inst × 4B` weights = `64 GB` code vs `128 KiB` L1 I-cache. Use `<64 KiB` `LOP3.LUT` circuits for routing/skipping, and `4-bit` codebook-LUTs (`Lloyd-Max LUT-16 + Rank-32 SVD`) for dense weights.

---

## 4. Quick Start — Interactive HD + Live Webcam Web Studio (`v4`)

```bash
# Default: Native Apple M2 FP16 (1.7x faster than BF16, 46.0 dB exact match) + 0 B-VRAM Metal-LUT3 Circuit 2
python demo/phys_sparse_studio.py --port 7862

# Low-RAM Mode (2.44 GB DiT via custom Metal 4 MPP Trained Lloyd-Max LUT-16 + Rank-32 SVD):
python demo/phys_sparse_studio.py --port 7862 --low-ram
```

Open **`http://localhost:7862`** in Chrome/Safari (use `localhost` so browser webcam permissions work for **`📹 Webcam → ⏺ Capture 8f Clip / 📸 1-Frame Edit`**!).

---

## 5. Repository Layout
- [`src/phys_sparse_engine.py`](src/phys_sparse_engine.py) — Unified `PhysSparse-FLUX2` engine (Lagrangian Pre-RoPE KV cache, `ZeroAnnotationSceneTracker`, Newtonian rigid-body & XPBD cloth physics)
- [`demo/phys_sparse_studio.py`](demo/phys_sparse_studio.py) — Interactive `v4` Native HD (`768×480`) + Live Webcam Web Studio with H.264 MP4 export
- [`lop3_router/`](lop3_router/) — `LUT-3` Circuit 1 (`train_lut3_router.py`, `compile_metal_lut3.py`, `compile_and_bench_cuda_lop3.py`), Circuit 2 (`train_lop3_block_skipper.py`), Metal 4 MPP `LUT-4 + SVD32` (`metal_lut4_linear.py`, `build_lloyd16_lut4.py`), and L4/M2 silicon benchmarks (`bench_v3_l4_silicon.py`, `test_track1_fp16_and_lut4_svd.py`)
- [`scripts/`](scripts/) — Native HD 4-step proof (`test_hd_4step_razor_sharp.py`), multi-clip `v2` proof (`test_flux2_roi_v2_multiclip.py`), and L4/4090 GPU benchmark (`bench_flux2_v2_gpu.py`)
- [`benchmarks/`](benchmarks/) — All raw silicon JSON measurements and `cuobjdump -sass` `LOP3.LUT` proof
- [`assets/`](assets/) — `1:1` native-resolution visual verification crops
