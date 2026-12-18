"""Export & Silicon-Verify Trained Sana-AnchorFlow (Stage D Self-Forcing + O(1) Self-Anchoring + Tiny-DC-AE)
natively on Apple M2 Neural Engine (CoreML MLProgram FP16 / W8A16) at 384x384.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sana_anchorflow import SanaAnchorFlow
from tiny_dcae import TinyDCAE

LATENT_SCALE = 0.41407


def dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024)


def bench_ml(ml: ct.models.MLModel, inp: dict, warmup: int = 3, iters: int = 12):
    out = ml.predict(inp)
    for _ in range(warmup):
        ml.predict(inp)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = ml.predict(inp)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.mean(ts)), out


class TinyDCAEEncWrap(nn.Module):
    def __init__(self, vae: TinyDCAE):
        super().__init__()
        self.vae = vae

    def forward(self, img_m11: torch.Tensor):
        z_raw, (s1, s2, s3) = self.vae.encode_with_skips(img_m11)
        return z_raw, s1, s2, s3


class TinyDCAEDecWrap(nn.Module):
    def __init__(self, vae: TinyDCAE):
        super().__init__()
        self.vae = vae

    def forward(
        self,
        z_out_raw: torch.Tensor,
        z_src_raw: torch.Tensor,
        img_m11: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
    ):
        out, keep_mask = self.vae.decode_edited(z_out_raw, z_src_raw, img_m11, (s1, s2, s3))
        return out, keep_mask


class SanaAnchorStepWrap(nn.Module):
    """Single-step Sana-AnchorFlow DiT with O(1) 2.03 MB Linear-Attention Self-Anchoring."""

    def __init__(self, sana: SanaAnchorFlow):
        super().__init__()
        self.sana = sana

    def forward(
        self,
        z_in: torch.Tensor,        # [1, 96, 12, 12] = [z_t, z_src, z_prev]
        t_scaled: torch.Tensor,    # [1] in [0, 1000]
        cond_emb: torch.Tensor,    # [1, 96, 2304]
        anc_state: torch.Tensor,   # [28, 1, 36, 33, 32]
        anchor_on: torch.Tensor,   # [1, 1, 1, 1]
    ) -> torch.Tensor:
        self.sana.anchor_ctx.mode = "inject"
        self.sana.anchor_ctx.anchor_on = anchor_on
        self.sana.anchor_ctx.inject_states = [anc_state[i] for i in range(self.sana.num_layers)]
        return self.sana.dit(
            hidden_states=z_in,
            encoder_hidden_states=cond_emb,
            timestep=t_scaled,
            return_dict=False,
        )[0]


def main():
    ckpt_dir = ROOT / "checkpoints" / "sana_anchorflow"
    out_dir = ROOT / "results" / "sana_anchorflow_coreml"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[M2 ANE Export] Loading trained Stage-D Self-Forcing checkpoint...", flush=True)
    ck = torch.load(ckpt_dir / "sana_stageD_selfforcing_best.pt", map_location="cpu", weights_only=False)
    pc = torch.load(ckpt_dir / "demo_prompt_cache.pt", map_location="cpu", weights_only=False)

    vae = TinyDCAE().eval()
    vae.load_state_dict({k: v.float() for k, v in ck["vae_fp16"].items()})

    sana = SanaAnchorFlow.from_pretrained("Efficient-Large-Model/Sana_600M_512px_diffusers").eval()
    sana.load_state_dict({k: v.float() for k, v in ck["sana_ema_bf16"].items()})

    results = {}

    # 1. Export TinyDCAE Encoder (with skips) -> FP16 CoreML ANE
    print("\n--- 1. Exporting Trained TinyDCAE Encoder (384x384, FP16 ANE) ---", flush=True)
    enc_w = TinyDCAEEncWrap(vae).eval()
    x_img = torch.randn(1, 3, 384, 384)
    with torch.no_grad():
        pt_z, pt_s1, pt_s2, pt_s3 = enc_w(x_img)
        exp_enc = torch.export.export(enc_w, (x_img,)).run_decompositions({})
    ml_enc = ct.convert(
        exp_enc,
        inputs=[ct.TensorType(name="img_m11", shape=(1, 3, 384, 384), dtype=np.float16)],
        outputs=[
            ct.TensorType(name="z_raw", dtype=np.float16),
            ct.TensorType(name="s1", dtype=np.float16),
            ct.TensorType(name="s2", dtype=np.float16),
            ct.TensorType(name="s3", dtype=np.float16),
        ],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    p_enc = out_dir / "tiny_dcae_enc_384_fp16.mlpackage"
    ml_enc.save(str(p_enc))
    med_enc, _, out_enc = bench_ml(ml_enc, {"img_m11": x_img.numpy().astype(np.float16)})
    mae_enc = float(np.mean(np.abs(pt_z.numpy() - out_enc["z_raw"].astype(np.float32))))
    results["tiny_dcae_enc_ms"] = round(med_enc, 2)
    results["tiny_dcae_enc_mb"] = round(dir_size_mb(p_enc), 2)
    results["tiny_dcae_enc_mae"] = round(mae_enc, 5)
    print(f"  [TinyDCAE Enc FP16] {med_enc:.2f} ms | MAE={mae_enc:.5f} | {results['tiny_dcae_enc_mb']} MB", flush=True)

    # 2. Export TinyDCAE Contour-Refined Pixel-Bypass Decoder -> FP16 CoreML ANE
    print("\n--- 2. Exporting Trained TinyDCAE Pixel-Bypass Decoder (384x384, FP16 ANE) ---", flush=True)
    dec_w = TinyDCAEDecWrap(vae).eval()
    z_out_dummy = pt_z + 0.1 * torch.randn_like(pt_z)
    with torch.no_grad():
        pt_dec, pt_km = dec_w(z_out_dummy, pt_z, x_img, pt_s1, pt_s2, pt_s3)
        exp_dec = torch.export.export(dec_w, (z_out_dummy, pt_z, x_img, pt_s1, pt_s2, pt_s3)).run_decompositions({})
    ml_dec = ct.convert(
        exp_dec,
        inputs=[
            ct.TensorType(name="z_out_raw", shape=tuple(pt_z.shape), dtype=np.float16),
            ct.TensorType(name="z_src_raw", shape=tuple(pt_z.shape), dtype=np.float16),
            ct.TensorType(name="img_m11", shape=(1, 3, 384, 384), dtype=np.float16),
            ct.TensorType(name="s1", shape=tuple(pt_s1.shape), dtype=np.float16),
            ct.TensorType(name="s2", shape=tuple(pt_s2.shape), dtype=np.float16),
            ct.TensorType(name="s3", shape=tuple(pt_s3.shape), dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name="out_m11", dtype=np.float16),
            ct.TensorType(name="keep_mask", dtype=np.float16),
        ],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    p_dec = out_dir / "tiny_dcae_dec_384_fp16.mlpackage"
    ml_dec.save(str(p_dec))
    med_dec, _, out_dec = bench_ml(
        ml_dec,
        {
            "z_out_raw": z_out_dummy.numpy().astype(np.float16),
            "z_src_raw": pt_z.numpy().astype(np.float16),
            "img_m11": x_img.numpy().astype(np.float16),
            "s1": pt_s1.numpy().astype(np.float16),
            "s2": pt_s2.numpy().astype(np.float16),
            "s3": pt_s3.numpy().astype(np.float16),
        },
    )
    mae_dec = float(np.mean(np.abs(pt_dec.numpy() - out_dec["out_m11"].astype(np.float32))))
    results["tiny_dcae_dec_ms"] = round(med_dec, 2)
    results["tiny_dcae_dec_mb"] = round(dir_size_mb(p_dec), 2)
    results["tiny_dcae_dec_mae"] = round(mae_dec, 5)
    print(f"  [TinyDCAE Dec FP16] {med_dec:.2f} ms | MAE={mae_dec:.5f} | {results['tiny_dcae_dec_mb']} MB", flush=True)

    # 3. Export Trained Sana-AnchorFlow (593.5M + O(1) Self-Anchoring) -> W8A16 CoreML ANE
    print("\n--- 3. Exporting Trained Sana-AnchorFlow 593.5M (384x384, W8A16 ANE) ---", flush=True)
    dit_w = SanaAnchorStepWrap(sana).eval()
    z_in_d = torch.randn(1, 96, 12, 12)
    t_d = torch.tensor([1000.0])
    c_d = pc["embs"][1:2].float()
    anc_d = torch.zeros(28, 1, 36, 33, 32)
    aon_d = torch.ones(1, 1, 1, 1)
    with torch.no_grad():
        pt_v = dit_w(z_in_d, t_d, c_d, anc_d, aon_d).numpy()
        exp_dit = torch.export.export(dit_w, (z_in_d, t_d, c_d, anc_d, aon_d)).run_decompositions({})
    ml_dit_fp16 = ct.convert(
        exp_dit,
        inputs=[
            ct.TensorType(name="z_in", shape=(1, 96, 12, 12), dtype=np.float16),
            ct.TensorType(name="t_scaled", shape=(1,), dtype=np.float16),
            ct.TensorType(name="cond_emb", shape=tuple(c_d.shape), dtype=np.float16),
            ct.TensorType(name="anc_state", shape=(28, 1, 36, 33, 32), dtype=np.float16),
            ct.TensorType(name="anchor_on", shape=(1, 1, 1, 1), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="v_pred", dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    cfg8 = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
    )
    ml_dit_w8 = cto.linear_quantize_weights(ml_dit_fp16, config=cfg8)
    del ml_dit_fp16
    gc.collect()
    p_dit = out_dir / "sana_anchorflow_384_w8a16.mlpackage"
    ml_dit_w8.save(str(p_dit))
    del ml_dit_w8
    gc.collect()

    ml_dit = ct.models.MLModel(str(p_dit), compute_units=ct.ComputeUnit.ALL)
    dit_inp = {
        "z_in": z_in_d.numpy().astype(np.float16),
        "t_scaled": t_d.numpy().astype(np.float16),
        "cond_emb": c_d.numpy().astype(np.float16),
        "anc_state": anc_d.numpy().astype(np.float16),
        "anchor_on": aon_d.numpy().astype(np.float16),
    }
    med_dit, _, out_dit = bench_ml(ml_dit, dit_inp, warmup=3, iters=10)
    mae_dit = float(np.mean(np.abs(pt_v - out_dit["v_pred"].astype(np.float32))))
    results["sana_dit_w8_ms"] = round(med_dit, 2)
    results["sana_dit_w8_mb"] = round(dir_size_mb(p_dit), 1)
    results["sana_dit_w8_mae"] = round(mae_dit, 5)
    e2e_1 = med_enc + med_dit + med_dec
    e2e_2 = med_enc + 2 * med_dit + med_dec
    results["m2_ane_e2e_1step_ms"] = round(e2e_1, 2)
    results["m2_ane_e2e_1step_fps"] = round(1000.0 / e2e_1, 2)
    results["m2_ane_e2e_2step_ms"] = round(e2e_2, 2)
    results["m2_ane_e2e_2step_fps"] = round(1000.0 / e2e_2, 2)
    print(f"  [Sana-AnchorFlow W8A16] {med_dit:.2f} ms | MAE={mae_dit:.5f} | {results['sana_dit_w8_mb']} MB", flush=True)
    print(f"  ==> REAL APPLE M2 ANE E2E @ 384px: 1-step = {e2e_1:.2f} ms ({1000/e2e_1:.2f} FPS!) | 2-step = {e2e_2:.2f} ms ({1000/e2e_2:.2f} FPS!)", flush=True)

    # 4. End-to-End Real Apple M2 ANE Inference Proof on User Webcam Portrait!
    webcam_path = ROOT / "demo" / "sparse_edit_images" / "01_portrait_webcam.png"
    if webcam_path.exists():
        w_im = Image.open(webcam_path).convert("RGB").resize((384, 384), Image.LANCZOS)
        x_np = (np.asarray(w_im, dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1.0).astype(np.float16)
        enc_o = ml_enc.predict({"img_m11": x_np})
        z_sr = enc_o["z_raw"].astype(np.float32)
        z_src = z_sr * LATENT_SCALE
        z_zero = np.zeros_like(z_src)
        anc_z = np.zeros((28, 1, 36, 33, 32), dtype=np.float16)
        aon_0 = np.zeros((1, 1, 1, 1), dtype=np.float16)

        rng = np.random.default_rng(42)
        eps0 = rng.standard_normal(z_src.shape).astype(np.float32)

        tiles = [(w_im, "Orig Webcam (M2 Input)")]
        for prompt, lbl in [
            ("change his hair to bright vibrant red hair", f"M2 ANE 2-Step Red Hair ({e2e_2:.0f}ms)"),
            ("change his sweater to a bright blue denim jacket", f"M2 ANE 2-Step Blue Jacket ({e2e_2:.0f}ms)"),
            ("make his hair silver", f"M2 ANE 2-Step Silver Hair ({e2e_2:.0f}ms)"),
            ("put stylish black sunglasses on him", f"M2 ANE 1-Step Sunglasses ({e2e_1:.0f}ms)"),
        ]:
            pi = pc["p2idx"][prompt]
            c_np = pc["embs"][pi : pi + 1].float().numpy().astype(np.float16)
            t_run0 = time.perf_counter()
            if "1-Step" in lbl:
                z_in = np.concatenate([eps0, z_src, z_zero], axis=1).astype(np.float16)
                v1 = ml_dit.predict({"z_in": z_in, "t_scaled": np.array([1000.0], dtype=np.float16), "cond_emb": c_np, "anc_state": anc_z, "anchor_on": aon_0})["v_pred"].astype(np.float32)
                zg = eps0 - v1
            else:
                z_in1 = np.concatenate([eps0, z_src, z_zero], axis=1).astype(np.float16)
                v1 = ml_dit.predict({"z_in": z_in1, "t_scaled": np.array([1000.0], dtype=np.float16), "cond_emb": c_np, "anc_state": anc_z, "anchor_on": aon_0})["v_pred"].astype(np.float32)
                zm = eps0 - 0.35 * v1
                z_in2 = np.concatenate([zm, z_src, z_zero], axis=1).astype(np.float16)
                v2 = ml_dit.predict({"z_in": z_in2, "t_scaled": np.array([650.0], dtype=np.float16), "cond_emb": c_np, "anc_state": anc_z, "anchor_on": aon_0})["v_pred"].astype(np.float32)
                zg = zm - 0.65 * v2
            dec_o = ml_dec.predict({
                "z_out_raw": (zg / LATENT_SCALE).astype(np.float16),
                "z_src_raw": enc_o["z_raw"],
                "img_m11": x_np,
                "s1": enc_o["s1"],
                "s2": enc_o["s2"],
                "s3": enc_o["s3"],
            })
            ms_wall = (time.perf_counter() - t_run0) * 1000.0
            arr = ((np.clip(dec_o["out_m11"][0].astype(np.float32), -1, 1) * 0.5 + 0.5).transpose(1, 2, 0) * 255).astype(np.uint8)
            tiles.append((Image.fromarray(arr), f"{lbl} [wall {ms_wall:.0f}ms]"))

        S = 320
        sheet = Image.new("RGB", (S * len(tiles), S + 28), (12, 16, 26))
        draw = ImageDraw.Draw(sheet)
        for i, (im, lb) in enumerate(tiles):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (i * S, 28))
            draw.text((i * S + 8, 7), lb, fill=(134, 239, 172) if i > 0 else (235, 243, 255))
        proof_path = out_dir / "m2_ane_sana_anchorflow_proof.jpg"
        sheet.save(proof_path, quality=94)
        print(f"Saved Apple M2 ANE visual proof -> {proof_path}", flush=True)

    (out_dir / "m2_ane_bench.json").write_text(json.dumps(results, indent=2))
    print("\nFINAL M2 ANE BENCHMARK:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
