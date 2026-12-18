"""Export & Benchmark NVIDIA Sana-Sprint-0.6B DiT (593.5M, Linear Attention) + 32-ch DC-AE
natively on Apple M2 Neural Engine (FP16, W8A16, W4A16) at 384x384 (12x12 tokens) & 512x512 (16x16 tokens).
"""
import gc
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
from diffusers import AutoencoderDC, SanaTransformer2DModel


def bench_ml(ml: ct.models.MLModel, inp: dict, warmup: int = 4, iters: int = 15) -> tuple[float, float, dict]:
    out = ml.predict(inp)
    for _ in range(warmup):
        ml.predict(inp)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        ml.predict(inp)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.mean(ts)), out


def dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024)


class DCAEEncWrap(nn.Module):
    def __init__(self, vae: AutoencoderDC):
        super().__init__()
        self.enc = vae.encoder
    def forward(self, img_m11: torch.Tensor) -> torch.Tensor:
        return self.enc(img_m11)


class DCAEDecWrap(nn.Module):
    def __init__(self, vae: AutoencoderDC):
        super().__init__()
        self.dec = vae.decoder
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z).clamp(-1.0, 1.0)


class SanaDiTWrap(nn.Module):
    """Single-step Sana-600M DiT wrapper with static text seq len (e.g. 64 tokens, cached Gemma2 emb)."""
    def __init__(self, dit: SanaTransformer2DModel):
        super().__init__()
        self.dit = dit
    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        guidance: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        return self.dit(
            hidden_states=z,
            encoder_hidden_states=cond,
            timestep=t,
            guidance=guidance,
            return_dict=False,
        )[0]


def export_and_bench_variants(
    name: str,
    mod: nn.Module,
    example_args: tuple,
    input_specs: list,
    out_dir: Path,
    run_w4: bool = False,
):
    print(f"\n--- Exporting {name} ---", flush=True)
    with torch.no_grad():
        pt_out = mod(*example_args).numpy()
        exp = torch.export.export(mod, example_args).run_decompositions({})

    ml_fp16 = ct.convert(
        exp,
        inputs=input_specs,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    p16 = out_dir / f"{name}_fp16.mlpackage"
    ml_fp16.save(str(p16))

    inp = {}
    for spec, t in zip(input_specs, example_args):
        dt = np.float16 if spec.dtype == np.float16 else np.float32
        inp[spec.name] = t.numpy().astype(dt)

    med16, mean16, out16 = bench_ml(ml_fp16, inp)
    k16 = next(iter(out16.keys()))
    mae16 = float(np.mean(np.abs(pt_out - out16[k16].astype(np.float32))))
    sz16 = dir_size_mb(p16)
    print(f"  [{name:20s}] FP16  | {med16:6.2f} ms median ({mean16:6.2f} ms mean) | MAE={mae16:.5f} | {sz16:6.1f} MB", flush=True)

    # W8A16 linear weight quantization
    cfg8 = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
    )
    ml_w8 = cto.linear_quantize_weights(ml_fp16, config=cfg8)
    p8 = out_dir / f"{name}_w8a16.mlpackage"
    ml_w8.save(str(p8))
    ml_w8_l = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.ALL)
    med8, mean8, out8 = bench_ml(ml_w8_l, inp)
    k8 = next(iter(out8.keys()))
    mae8 = float(np.mean(np.abs(pt_out - out8[k8].astype(np.float32))))
    sz8 = dir_size_mb(p8)
    print(f"  [{name:20s}] W8A16 | {med8:6.2f} ms median ({mean8:6.2f} ms mean) | MAE={mae8:.5f} | {sz8:6.1f} MB", flush=True)

    res = {"fp16_ms": med16, "w8_ms": med8, "fp16_mb": sz16, "w8_mb": sz8, "mae_fp16": mae16, "mae_w8": mae8}

    if run_w4:
        try:
            cfg4 = cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32, weight_threshold=512
                )
            )
            ml_w4 = cto.linear_quantize_weights(ml_fp16, config=cfg4)
            p4 = out_dir / f"{name}_w4a16.mlpackage"
            ml_w4.save(str(p4))
            ml_w4_l = ct.models.MLModel(str(p4), compute_units=ct.ComputeUnit.ALL)
            med4, mean4, out4 = bench_ml(ml_w4_l, inp)
            k4 = next(iter(out4.keys()))
            mae4 = float(np.mean(np.abs(pt_out - out4[k4].astype(np.float32))))
            sz4 = dir_size_mb(p4)
            print(f"  [{name:20s}] W4A16 | {med4:6.2f} ms median ({mean4:6.2f} ms mean) | MAE={mae4:.5f} | {sz4:6.1f} MB", flush=True)
            res["w4_ms"] = med4
            res["w4_mb"] = sz4
            res["mae_w4"] = mae4
            del ml_w4, ml_w4_l
        except Exception as e:
            print(f"  [{name:20s}] W4A16 failed: {e}", flush=True)

    del ml_fp16, ml_w8, ml_w8_l, exp
    gc.collect()
    return res


def main():
    repo = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
    out_dir = Path("/Volumes/SSD/cpugen/keyprop-edge/results/sana_ane_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading AutoencoderDC + SanaTransformer2DModel (600M)...", flush=True)
    dcae = AutoencoderDC.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32).eval()
    dit = SanaTransformer2DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=torch.float32).eval()

    # Check if attention processors need standard AttnProcessor for torch.export
    from diffusers.models.attention_processor import SanaLinearAttnProcessor2_0
    print("DiT attn processors sample:", {k: type(v).__name__ for k, v in list(dit.attn_processors.items())[:4]})

    for sz in (384, 512):
        lat = sz // 32
        print(f"\n================ BENCHMARKING SANA-600M + DC-AE @ {sz}x{sz} (latent {lat}x{lat}x32 = {lat*lat} tokens) ================", flush=True)
        d_img = torch.randn(1, 3, sz, sz)
        d_z = torch.randn(1, 32, lat, lat)
        d_t = torch.tensor([1.0], dtype=torch.float32)
        d_g = torch.tensor([4.5], dtype=torch.float32)
        d_cond = torch.randn(1, 64, 2304)

        r_enc = export_and_bench_variants(
            f"dcae_enc_{sz}", DCAEEncWrap(dcae).eval(), (d_img,),
            [ct.TensorType(name="img_m11", shape=d_img.shape, dtype=np.float16)],
            out_dir, run_w4=False,
        )
        r_dec = export_and_bench_variants(
            f"dcae_dec_{sz}", DCAEDecWrap(dcae).eval(), (d_z,),
            [ct.TensorType(name="z", shape=d_z.shape, dtype=np.float16)],
            out_dir, run_w4=False,
        )
        r_dit = export_and_bench_variants(
            f"sana600m_dit_{sz}", SanaDiTWrap(dit).eval(), (d_z, d_t, d_g, d_cond),
            [
                ct.TensorType(name="z", shape=d_z.shape, dtype=np.float16),
                ct.TensorType(name="t", shape=d_t.shape, dtype=np.float16),
                ct.TensorType(name="guidance", shape=d_g.shape, dtype=np.float16),
                ct.TensorType(name="cond", shape=d_cond.shape, dtype=np.float16),
            ],
            out_dir, run_w4=True,
        )

        # Compute full end-to-end 1-step & 2-step FPS
        for tag, enc_ms, dec_ms, dit_ms in [
            ("FP16", r_enc["fp16_ms"], r_dec["fp16_ms"], r_dit["fp16_ms"]),
            ("W8A16", r_enc["w8_ms"], r_dec["w8_ms"], r_dit["w8_ms"]),
            ("W8-VAE + W4-DiT", r_enc["w8_ms"], r_dec["w8_ms"], r_dit.get("w4_ms", r_dit["w8_ms"])),
        ]:
            t_1s = enc_ms + dit_ms + dec_ms
            t_2s = enc_ms + 2.0 * dit_ms + dec_ms
            print(
                f"  >>> E2E @{sz}px [{tag:15s}]: "
                f"1-step = {t_1s:6.1f} ms ({1000.0/t_1s:4.1f} FPS) | "
                f"2-step = {t_2s:6.1f} ms ({1000.0/t_2s:4.1f} FPS) "
                f"[enc={enc_ms:.1f} + dit={dit_ms:.1f} + dec={dec_ms:.1f}]",
                flush=True,
            )


if __name__ == "__main__":
    main()
