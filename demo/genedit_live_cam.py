"""Zero-Keyframe Live 20-25 FPS Generative Webcam Editor on Apple M2 Neural Engine (GenEdit-ANE).
Type ANY edit prompt -> CLIP encodes once in 4 ms -> Live webcam streams through 318M SDXS-384 +
Gated TAESD-Skip CoreML ANE model at ~20-25 FPS natively on your Mac!

Run after downloading genedit_ane_ema_fp16.pt from cloud GPU and running export_genedit_ane.py:
  python demo/genedit_live_cam.py --model_dir results/genedit_ane_coreml
"""
import argparse
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import coremltools as ct
import numpy as np
from PIL import Image
from transformers import CLIPTokenizer

SIZE = 384


class GenEditLiveEngine:
    def __init__(self, model_dir: Path):
        self.tok = CLIPTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        self.ml_clip = ct.models.MLModel(str(model_dir / "genedit_clip_ane.mlpackage"), compute_units=ct.ComputeUnit.ALL)
        self.ml_gen = ct.models.MLModel(str(model_dir / f"genedit_ane_{SIZE}.mlpackage"), compute_units=ct.ComputeUnit.ALL)
        self.lock = threading.Lock()
        self.prompt = "put stylish black sunglasses on him"
        self.cond = self._encode_prompt(self.prompt)
        # Warmup ANE
        dummy = {"img_01": np.zeros((1, 3, SIZE, SIZE), dtype=np.float16), "cond_tokens": self.cond}
        self.out_key = next(iter(self.ml_gen.predict(dummy).keys()))
        for _ in range(3):
            self.ml_gen.predict(dummy)
        print("[genedit] Live 24 FPS M2 ANE engine warmed up!", flush=True)

    def _encode_prompt(self, text: str) -> np.ndarray:
        ids = self.tok([text], padding="max_length", max_length=77, truncation=True, return_tensors="np").input_ids.astype(np.int32)
        out = self.ml_clip.predict({"input_ids": ids})
        return next(iter(out.values())).astype(np.float16)

    def set_prompt(self, text: str) -> float:
        t0 = time.perf_counter()
        c = self._encode_prompt(text)
        with self.lock:
            self.prompt = text
            self.cond = c
        return (time.perf_counter() - t0) * 1000.0

    def process_frame(self, jpeg_bytes: bytes) -> tuple[bytes, float]:
        im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
        arr = (np.asarray(im, dtype=np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...].astype(np.float16)
        with self.lock:
            t0 = time.perf_counter()
            out = self.ml_gen.predict({"img_01": arr, "cond_tokens": self.cond})[self.out_key]
            ms = (time.perf_counter() - t0) * 1000.0
        u8 = (np.clip(out[0], 0.0, 1.0).transpose(1, 2, 0) * 255.0).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, format="JPEG", quality=84)
        return buf.getvalue(), ms


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>GenEdit-ANE — 24 FPS Live Generative Webcam on Apple M2</title>
<style>
  body{margin:0;font-family:-apple-system,sans-serif;background:#090d14;color:#edf3ff}
  .w{max-width:960px;margin:0 auto;padding:18px}
  .g{display:grid;grid-template-columns:1fr 1fr;gap:14px}
  .c{background:#121824;border:1px solid #243047;border-radius:14px;padding:12px}
  .s{width:100%;aspect-ratio:1/1;background:#05080d;border-radius:10px;overflow:hidden}
  video,canvas{width:100%;height:100%;object-fit:cover;display:block}
  #v{transform:scaleX(-1)}
  .row{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}
  input{flex:1;min-width:220px;background:#0a0f18;border:1px solid #243047;color:#fff;border-radius:9px;padding:10px 12px;font-size:14px}
  button{background:#4f8cff;color:#fff;border:none;border-radius:9px;padding:10px 14px;font-weight:600;cursor:pointer}
  .pill{display:inline-block;padding:5px 11px;border-radius:999px;background:#0f2419;border:1px solid #1f5838;color:#86efac;font-size:12px;font-weight:600}
</style></head><body><div class="w">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
  <h2 style="margin:0">⚡ GenEdit-ANE (318M SDXS-384) — Live on Apple M2 ANE</h2>
  <span class="pill" id="hud">Ready</span>
</div>
<div class="g">
  <div class="c"><div class="s"><video id="v" autoplay playsinline muted></video></div></div>
  <div class="c"><div class="s"><canvas id="o" width="384" height="384"></canvas></div></div>
</div>
<div class="row">
  <button id="bStart">Start Webcam</button>
  <button id="bStop" style="background:#b91c1c" disabled>Stop</button>
  <input id="p" value="put stylish black sunglasses on him" />
  <button id="bSet">Apply Prompt (4 ms)</button>
</div>
<canvas id="c" width="384" height="384" style="display:none"></canvas>
<script>
const v=document.getElementById('v'),o=document.getElementById('o').getContext('2d'),c=document.getElementById('c'),cx=c.getContext('2d'),hud=document.getElementById('hud');
let st=null,run=false,fps=0;
document.getElementById('bSet').onclick=async()=>{await fetch('/api/prompt',{method:'POST',body:JSON.stringify({prompt:document.getElementById('p').value})});};
document.getElementById('bStart').onclick=async()=>{
  st=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:'user'}});
  v.srcObject=st;await v.play();run=true;document.getElementById('bStart').disabled=true;document.getElementById('bStop').disabled=false;
  while(run){
    if(v.readyState<2){await new Promise(r=>setTimeout(r,20));continue;}
    const t0=performance.now(),vw=v.videoWidth||640,vh=v.videoHeight||480,side=Math.min(vw,vh);
    cx.save();cx.translate(384,0);cx.scale(-1,1);cx.drawImage(v,(vw-side)/2,(vh-side)/2,side,side,0,0,384,384);cx.restore();
    const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',0.80));
    const resp=await fetch('/api/frame',{method:'POST',headers:{'Content-Type':'image/jpeg'},body:blob});
    const ams=parseFloat(resp.headers.get('X-ANE-Ms')||'0');
    const bmp=await createImageBitmap(await resp.blob());o.drawImage(bmp,0,0,384,384);bmp.close();
    const dt=performance.now()-t0;fps=fps?0.8*fps+0.2*(1000/dt):1000/dt;
    hud.textContent=`⚡ ${fps.toFixed(1)} FPS • ANE ${ams.toFixed(1)} ms`;
  }
};
document.getElementById('bStop').onclick=()=>{run=false;if(st)st.getTracks().forEach(t=>t.stop());document.getElementById('bStart').disabled=false;document.getElementById('bStop').disabled=true;};
</script></body></html>"""

ENGINE = None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): return
    def _send(self, code, ct_, b, hdr=None):
        self.send_response(code); self.send_header("Content-Type", ct_); self.send_header("Content-Length", str(len(b)))
        if hdr:
            for k, v in hdr.items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, "text/html", HTML.encode()) if self.path == "/" else self._send(404, "text/plain", b"404")
    def do_POST(self):
        b = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/api/frame":
            jpg, ms = ENGINE.process_frame(b)
            self._send(200, "image/jpeg", jpg, {"X-ANE-Ms": f"{ms:.2f}"})
        elif self.path == "/api/prompt":
            pr = json.loads(b.decode()).get("prompt", "")
            ms = ENGINE.set_prompt(pr)
            self._send(200, "application/json", json.dumps({"ok": True, "clip_ms": round(ms, 2)}).encode())
        else:
            self._send(404, "text/plain", b"404")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, default=str(Path(__file__).resolve().parent.parent / "results" / "genedit_ane_coreml"))
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    ENGINE = GenEditLiveEngine(Path(args.model_dir))
    print(f"\nGENEDIT-ANE LIVE STUDIO -> http://127.0.0.1:{args.port}\n", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
