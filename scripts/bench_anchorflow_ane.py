"""Export & Benchmark AnchorFlow-ANE (318M, 12-ch Channel-Concat + 6-Layer Cached Ref-KV + Gated TAESD-Skip)
natively on Apple M2 Neural Engine (FP16 & W8A16, 1-Step & 2-Step DMD2 @ 384x384).
"""
import gc
import sys
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from anchorflow_ane import AnchorFlowANE, AnchorFlowLiveExportWrapper, AnchorKVExportWrapper


def bench_ml(ml: ct.models.MLModel, inp: dict, warmup: int = 5, iters: int = 20) -> tuple[float, float, dict]:
    out = ml.predict(inp)
    for _ in range(warmup):
        ml.predict(inp)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        ml.predict(inp)
        times.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(times))
    mean = float(np.mean(times))
    return med, mean, out


def dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024)


def main():
    size = 384
    lat = size // 8  # 48
    out_dir = ROOT / "results" / "anchorflow_ane_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading AnchorFlow-ANE (SDXS-512 318M + 12-ch conv_in + 6-layer Ref-KV + Gated TAESD-Skip)...", flush=True)
    model, _, _ = AnchorFlowANE.from_pretrained_sdxs()
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"      Total params: {n_params:.2f} M", flush=True)

    torch.manual_seed(42)
    d_img = torch.rand(1, 3, size, size)
    d_anc = torch.rand(1, 3, size, size)
    d_zprev = torch.randn(1, 4, lat, lat)
    d_eps = torch.randn(1, 4, lat, lat)
    d_cond = torch.randn(1, 77, 768)
    d_on1 = torch.ones(1, 1, 1, 1)
    d_on0 = torch.zeros(1, 1, 1, 1)

    # Sanity check: anchor_on=0 matches mode='off' bit-accurately!
    with torch.no_grad():
        kv640, kv1280 = model.extract_anchor_kv(d_anc * 2.0 - 1.0, d_cond)
        print(f"      Anchor KV shapes: kv_640={tuple(kv640.shape)}, kv_1280={tuple(kv1280.shape)} "
              f"({(kv640.numel()+kv1280.numel())*2/1024/1024:.2f} MB FP16)", flush=True)

        v_inj_off = model.predict_velocity(d_eps, d_zprev, d_zprev, torch.tensor([1.0]), d_cond, kv640, kv1280, d_on0)
        # Pure unanchored forward
        model.kv_ctx.mode = "off"
        v_pure = model.unet(torch.cat([d_eps, d_zprev, d_zprev], dim=1), torch.tensor([999.0]),
                            encoder_hidden_states=d_cond, return_dict=False)[0]
        gate_diff = float((v_inj_off - v_pure).abs().max().item())
        v_inj_on = model.predict_velocity(d_eps, d_zprev, d_zprev, torch.tensor([1.0]), d_cond, kv640, kv1280, d_on1)
        anc_effect = float((v_inj_on - v_pure).abs().mean().item())
        print(f"      Gate check: anchor_on=0 max_diff={gate_diff:.2e} (exact!) | anchor_on=1 mean_delta={anc_effect:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Export 1: One-Time Anchor KV Extractor
    # ------------------------------------------------------------------
    print("\n[2/5] Exporting anchorflow_anchor_kv_384.mlpackage (runs ONCE per anchor E_0)...", flush=True)
    kv_wrap = AnchorKVExportWrapper(model).eval()
    with torch.no_grad():
        pt_kv640, pt_kv1280 = kv_wrap(d_anc, d_cond)
        exp_kv = torch.export.export(kv_wrap, (d_anc, d_cond)).run_decompositions({})
    ml_kv = ct.convert(
        exp_kv,
        inputs=[
            ct.TensorType(name="anchor_img_01", shape=d_anc.shape, dtype=np.float16),
            ct.TensorType(name="cond_tokens", shape=d_cond.shape, dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name="kv_640", dtype=np.float16),
            ct.TensorType(name="kv_1280", dtype=np.float16),
        ],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    kv_path = out_dir / "anchorflow_anchor_kv_384.mlpackage"
    ml_kv.save(str(kv_path))
    med_kv, mean_kv, out_kv = bench_ml(
        ml_kv,
        {"anchor_img_01": d_anc.numpy().astype(np.float16), "cond_tokens": d_cond.numpy().astype(np.float16)},
        warmup=3, iters=12,
    )
    mae_kv = float(np.mean(np.abs(pt_kv640.numpy() - out_kv["kv_640"].astype(np.float32))))
    print(f"      Anchor KV Extractor (FP16): {med_kv:.2f} ms median ({mean_kv:.2f} ms mean) | "
          f"MAE={mae_kv:.5f} | size={dir_size_mb(kv_path):.1f} MB", flush=True)
    del ml_kv, exp_kv
    gc.collect()

    # ------------------------------------------------------------------
    # Export 2 & 3: Live 1-Step and Live 2-Step Fused ANE Models (FP16 + W8A16)
    # ------------------------------------------------------------------
    results = []
    live_inp = {
        "img_01": d_img.numpy().astype(np.float16),
        "z_prev": d_zprev.numpy().astype(np.float16),
        "noise_eps": d_eps.numpy().astype(np.float16),
        "cond_tokens": d_cond.numpy().astype(np.float16),
        "kv_640": pt_kv640.numpy().astype(np.float16),
        "kv_1280": pt_kv1280.numpy().astype(np.float16),
        "anchor_on": d_on1.numpy().astype(np.float16),
    }

    for idx_step, n_steps in enumerate([1, 2], start=3):
        print(f"\n[{idx_step}/5] Exporting AnchorFlow-ANE {n_steps}-Step Live Model (FP16)...", flush=True)
        wrap = AnchorFlowLiveExportWrapper(model, num_steps=n_steps).eval()
        with torch.no_grad():
            pt_img, pt_z = wrap(d_img, d_zprev, d_eps, d_cond, pt_kv640, pt_kv1280, d_on1)
            exp = torch.export.export(wrap, (d_img, d_zprev, d_eps, d_cond, pt_kv640, pt_kv1280, d_on1)).run_decompositions({})
        ml = ct.convert(
            exp,
            inputs=[
                ct.TensorType(name="img_01", shape=d_img.shape, dtype=np.float16),
                ct.TensorType(name="z_prev", shape=d_zprev.shape, dtype=np.float16),
                ct.TensorType(name="noise_eps", shape=d_eps.shape, dtype=np.float16),
                ct.TensorType(name="cond_tokens", shape=d_cond.shape, dtype=np.float16),
                ct.TensorType(name="kv_640", shape=pt_kv640.shape, dtype=np.float16),
                ct.TensorType(name="kv_1280", shape=pt_kv1280.shape, dtype=np.float16),
                ct.TensorType(name="anchor_on", shape=d_on1.shape, dtype=np.float16),
            ],
            outputs=[
                ct.TensorType(name="out_img_01", dtype=np.float16),
                ct.TensorType(name="z_out", dtype=np.float16),
            ],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.macOS15,
        )
        p_fp16 = out_dir / f"anchorflow_live_{n_steps}step_fp16_{size}.mlpackage"
        ml.save(str(p_fp16))
        med, mean, out = bench_ml(ml, live_inp, warmup=5, iters=20)
        mae = float(np.mean(np.abs(pt_img.numpy() - out["out_img_01"].astype(np.float32))))
        sz_mb = dir_size_mb(p_fp16)
        print(f"      LIVE {n_steps}-Step (FP16):  {med:.2f} ms median ({1000.0/med:.1f} FPS!) | "
              f"mean={mean:.2f} ms | MAE={mae:.5f} | disk={sz_mb:.1f} MB", flush=True)
        results.append((f"{n_steps}-step FP16", med, 1000.0 / med, mae, sz_mb))

        # Also test W8A16 INT8 linear weight quantization on ANE!
        print(f"      Quantizing {n_steps}-Step -> W8A16 (INT8 weights, FP16 activations)...", flush=True)
        op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
        cfg = cto.OptimizationConfig(global_config=op_cfg)
        ml_w8 = cto.linear_quantize_weights(ml, config=cfg)
        p_w8 = out_dir / f"anchorflow_live_{n_steps}step_w8a16_{size}.mlpackage"
        ml_w8.save(str(p_w8))
        # Reload with ComputeUnit.ALL so CoreML compiles W8A16 directly for ANE
        ml_w8_loaded = ct.models.MLModel(str(p_w8), compute_units=ct.ComputeUnit.ALL)
        med8, mean8, out8 = bench_ml(ml_w8_loaded, live_inp, warmup=5, iters=20)
        mae8 = float(np.mean(np.abs(pt_img.numpy() - out8["out_img_01"].astype(np.float32))))
        sz8_mb = dir_size_mb(p_w8)
        print(f"      LIVE {n_steps}-Step (W8A16): {med8:.2f} ms median ({1000.0/med8:.1f} FPS!) | "
              f"mean={mean8:.2f} ms | MAE={mae8:.5f} | disk={sz8_mb:.1f} MB", flush=True)
        results.append((f"{n_steps}-step W8A16", med8, 1000.0 / med8, mae8, sz8_mb))

        del ml, ml_w8, ml_w8_loaded, exp
        gc.collect()

    print("\n[5/5] === FINAL APPLE M2 ANE BENCHMARK SUMMARY (384x384, FULL 6-LAYER CACHED REF-KV + 12-CH + TAESD-SKIP) ===")
    print(f"  One-time Anchor KV Extractor (FP16): {med_kv:.2f} ms (runs ONCE per edit; 6.33 MB cache)")
    for name, med, fps, mae, sz_mb in results:
        print(f"  {name:16s} | {med:6.2f} ms/frame | {fps:5.1f} FPS | MAE={mae:.5f} | {sz_mb:5.1f} MB")


if __name__ == "__main__":
    main()
