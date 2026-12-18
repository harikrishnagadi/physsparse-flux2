"""Export trained GenEdit-ANE checkpoint (genedit_ane_ema_fp16.pt) -> Single-Call Apple M2 CoreML ANE
(.mlpackage, ~40-42 ms / ~24-25 FPS @ 384x384!) + CLIP Text Encoder (.mlpackage, ~4 ms) + Parity & FPS check.
"""
import argparse
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from genedit_ane import GenEditANE, GenEditANECoreMLWrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="", help="Path to genedit_ane_ema_fp16.pt (blank = export base SDXS test)")
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "genedit_ane_coreml"))
    ap.add_argument("--size", type=int, default=384)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, text_encoder = GenEditANE.from_pretrained_sdxs()
    from diffusers.models.attention_processor import AttnProcessor
    model.unet.set_attn_processor(AttnProcessor())
    if args.ckpt and Path(args.ckpt).exists():
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("ema_fp16") or ck.get("ema") or ck.get("model")
        model.load_state_dict({k: v.float() for k, v in sd.items()})
        print(f"[load] Loaded trained GenEdit-ANE weights from {args.ckpt} (step={ck.get('step', '?')})", flush=True)
    model.eval()
    tokenizer.save_pretrained(out_dir / "tokenizer")

    # 1. Export CLIP text encoder (~4 ms on ANE)
    class ClipWrap(torch.nn.Module):
        def __init__(self, te):
            super().__init__()
            self.te = te
        def forward(self, input_ids):
            return self.te(input_ids, return_dict=False)[0]

    te_pkg = out_dir / "genedit_clip_ane.mlpackage"
    if not te_pkg.exists():
        print("[export 1/2] Exporting CLIP text encoder -> CoreML FP16...", flush=True)
        cw = ClipWrap(text_encoder.eval()).eval()
        d_ids = torch.zeros((1, 77), dtype=torch.long)
        with torch.no_grad():
            tr_te = torch.jit.trace(cw, (d_ids,))
        ml_te = ct.convert(
            tr_te,
            inputs=[ct.TensorType(name="input_ids", shape=(1, 77), dtype=np.int32)],
            outputs=[ct.TensorType(name="cond_tokens", dtype=np.float16)],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.macOS15,
        )
        ml_te.save(str(te_pkg))

    # 2. Export Single-Call Fused GenEdit-ANE (318M SDXS-384 + Gated TAESD-Skip)
    print(f"[export 2/2] Exporting Single-Call GenEdit-ANE ({args.size}x{args.size}) -> CoreML FP16...", flush=True)
    wrap = GenEditANECoreMLWrapper(model).eval()
    d_img = torch.rand(1, 3, args.size, args.size)
    d_cond = torch.randn(1, 77, 768)
    with torch.no_grad():
        pt_out = wrap(d_img, d_cond).numpy()
        exp = torch.export.export(wrap, (d_img, d_cond)).run_decompositions({})

    ml = ct.convert(
        exp,
        inputs=[
            ct.TensorType(name="img_01", shape=d_img.shape, dtype=np.float16),
            ct.TensorType(name="cond_tokens", shape=d_cond.shape, dtype=np.float16),
        ],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    ml_path = out_dir / f"genedit_ane_{args.size}.mlpackage"
    ml.save(str(ml_path))
    print(f"[export] Saved {ml_path}", flush=True)

    inp = {"img_01": d_img.numpy().astype(np.float16), "cond_tokens": d_cond.numpy().astype(np.float16)}
    out_d = ml.predict(inp)
    key = next(iter(out_d.keys()))
    mae = float(np.mean(np.abs(pt_out - out_d[key].astype(np.float32))))
    for _ in range(5):
        ml.predict(inp)
    t0 = time.perf_counter()
    for _ in range(25):
        ml.predict(inp)
    ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    print(f"[bench] GenEdit-ANE @ {args.size}x{args.size}: {ms:.2f} ms ({1000.0/ms:.1f} FPS!!) | FP16 parity MAE={mae:.5f}", flush=True)


if __name__ == "__main__":
    main()
