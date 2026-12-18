"""Live Real-Time Webcam Demo for MemProp-ANE v3 (55 FPS on Apple M2 Neural Engine)
+ On-Demand FLUX.2 SparseEdit-MPP Keyframe Capture (~12s on M2 GPU).

Run:
  /Volumes/SSD/cpugen/weight-compiled-dit/.venv/bin/python /Volumes/SSD/cpugen/keyprop-edge/demo/live_webcam_server.py
Open:
  http://127.0.0.1:7860
"""
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
sys.path.insert(0, str(ROOT / "src"))
from memprop_model import StaticDinoEncoder
from memprop_v3_model import MemPropV3System, extract_fine_features

SIZE = 384
DINO_SIZE = 280
GRID_G = DINO_SIZE // 14

ML_PATH = ROOT / "results" / "eval_memprop_v3_m2" / "memprop_v3_fused_ane_384.mlpackage"
CKPT_PATH = ROOT / "results" / "train_memprop_v3_m2" / "memprop_v3_best.pt"
KF_DIR = ROOT / "demo" / "keyframes"
KF_DIR.mkdir(parents=True, exist_ok=True)

IRIS_BIN = "/Volumes/SSD/cpugen/webui/iris_compiled"
FLUX_DIR = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b"
SQ8_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_dit.mx48"
LR_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_sgl19_only.bin"


class LazyFluxWorker:
    """Persistent FLUX.2 SparseEdit-MPP worker launched lazily when user captures a new keyframe."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _ensure_started(self):
        if self.proc is not None and self.proc.poll() is None:
            return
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
        print("[flux] Starting FLUX.2 SparseEdit-MPP worker...", flush=True)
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
                print("[flux] FLUX.2 SparseEdit-MPP ready!", flush=True)
                break

    def edit(self, ref_path: Path, prompt: str, out_path: Path, seed: int = 42) -> float:
        with self.lock:
            self._ensure_started()
            self.proc.stdin.write(f"REF {ref_path}\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stderr.readline()
                if not line:
                    raise RuntimeError("iris_compiled died on REF")
                if "SET OK" in line:
                    break
            clean_p = prompt.replace("\t", " ").replace("\n", " ").strip()
            self.proc.stdin.write(f"{seed}\t4\t{SIZE}\t{SIZE}\t{out_path}\t{clean_p}\n")
            self.proc.stdin.flush()
            t0 = time.perf_counter()
            while True:
                line = self.proc.stderr.readline()
                if not line:
                    raise RuntimeError("iris_compiled died mid-edit")
                m = re.search(r"SERVE DONE (\d+) ([0-9.]+)", line)
                if m:
                    if int(m.group(1)) != 0:
                        raise RuntimeError(f"FLUX.2 edit failed rc={m.group(1)}")
                    return time.perf_counter() - t0


class LiveEngine:
    def __init__(self):
        print(f"[ane] Loading {ML_PATH} onto Apple M2 Neural Engine...", flush=True)
        self.ml = ct.models.MLModel(str(ML_PATH), compute_units=ct.ComputeUnit.CPU_AND_NE)
        # Warmup ANE once
        dummy = {
            "i_t": np.zeros((1, 3, SIZE, SIZE), dtype=np.float16),
            "k_0": np.zeros((1, GRID_G * GRID_G, 384), dtype=np.float16),
            "v_0": np.zeros((1, GRID_G * GRID_G, 7), dtype=np.float16),
            "e_0": np.zeros((1, 3, SIZE, SIZE), dtype=np.float16),
            "f_0": np.zeros((1, 12, 96, 96), dtype=np.float16),
            "style_0": np.zeros((1, 256), dtype=np.float16),
        }
        out_d = self.ml.predict(dummy)
        self.out_key = next(iter(out_d.keys()))
        for _ in range(3):
            self.ml.predict(dummy)
        print("[ane] MemProp-ANE v3 warmed up!", flush=True)

        # Lightweight CPU keyframe encoder (runs ONLY once when switching/capturing keyframe!)
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        self.system = MemPropV3System(base_ch=ckpt["args"].get("base_ch", 64), style_dim=256, out_size=SIZE).eval()
        self.system.load_state_dict(ckpt["model"])
        self.dino = StaticDinoEncoder(AutoModel.from_pretrained("facebook/dinov2-small").eval(), img_size=DINO_SIZE).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        self.flux = LazyFluxWorker()
        self.ane_lock = threading.Lock()
        self.keyframes = {}
        self.active_id = None

        # Pre-load existing webcam FLUX.2 SparseEdit-MPP keyframes so live camera works in 1 click!
        presets = [
            ("preset_red_hair", "Red Hair (Preloaded)",
             Path("/Volumes/SSD/cpugen/webui/outputs/sedit_in_1797422293_30d2cc.png"),
             Path("/Volumes/SSD/cpugen/webui/outputs/sedit_1797422293_808a3c.png")),
            ("preset_sunglasses", "Black Sunglasses (Preloaded)",
             Path("/Volumes/SSD/cpugen/webui/outputs/sedit_in_1797422143_67c0c5.png"),
             Path("/Volumes/SSD/cpugen/webui/outputs/sedit_1797422143_ad29ba.png")),
        ]
        for kid, label, p_in, p_ed in presets:
            if p_in.exists() and p_ed.exists():
                self.register_keyframe(kid, label, p_in, p_ed)

    @torch.no_grad()
    def register_keyframe(self, kid: str, label: str, src_path: Path, ed_path: Path):
        im0 = Image.open(src_path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        ime = Image.open(ed_path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        i0 = torch.from_numpy(np.asarray(im0, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        e0 = torch.from_numpy(np.asarray(ime, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        m0 = F.avg_pool2d(torch.clamp((torch.norm(e0 - i0, dim=1, keepdim=True) - 0.07) / 0.14, 0.0, 1.0), 3, 1, 1)
        x_d = (F.interpolate(i0, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False) - self.mean) / self.std
        k0 = self.dino(x_d).numpy().astype(np.float16)
        v0 = F.interpolate(torch.cat([e0, e0 - i0, m0], dim=1), size=(GRID_G, GRID_G), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2).numpy().astype(np.float16)
        f0 = extract_fine_features(i0, fine_size=96).numpy().astype(np.float16)
        s0 = self.system.style_enc(i0, e0, m0).numpy().astype(np.float16)

        buf = io.BytesIO()
        ime.save(buf, format="JPEG", quality=88)
        self.keyframes[kid] = {
            "id": kid,
            "label": label,
            "k_0": k0,
            "v_0": v0,
            "e_0": e0.numpy().astype(np.float16),
            "f_0": f0,
            "style_0": s0,
            "thumb_jpeg": buf.getvalue(),
        }
        if self.active_id is None:
            self.active_id = kid
        print(f"[kf] Registered keyframe '{kid}': {label}", flush=True)

    def process_frame(self, jpeg_bytes: bytes) -> tuple[bytes, float]:
        kf = self.keyframes.get(self.active_id)
        if kf is None:
            return jpeg_bytes, 0.0
        im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
        arr = (np.asarray(im, dtype=np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...].astype(np.float16)

        inp = {
            "i_t": arr,
            "k_0": kf["k_0"],
            "v_0": kf["v_0"],
            "e_0": kf["e_0"],
            "f_0": kf["f_0"],
            "style_0": kf["style_0"],
        }
        with self.ane_lock:
            t0 = time.perf_counter()
            out = self.ml.predict(inp)[self.out_key]
            ane_ms = (time.perf_counter() - t0) * 1000.0

        out_u8 = (np.clip(out[0], 0.0, 1.0).transpose(1, 2, 0) * 255.0).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(out_u8).save(buf, format="JPEG", quality=82)
        return buf.getvalue(), ane_ms

    def capture_and_edit(self, jpeg_bytes: bytes, prompt: str) -> dict:
        ts = int(time.time())
        kid = f"kf_{ts}"
        src_p = KF_DIR / f"{kid}_in.png"
        ed_p = KF_DIR / f"{kid}_ed.png"
        im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        im.save(src_p)
        dt = self.flux.edit(src_p, prompt, ed_p, seed=42)
        self.register_keyframe(kid, prompt[:42], src_p, ed_p)
        self.active_id = kid
        return {"id": kid, "label": prompt[:42], "edit_sec": round(dt, 1)}


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MemProp-ANE v3 — Live 55 FPS Apple M2 Webcam Studio</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#243047; --txt:#e8f0ff; --muted:#8fa2c4; --acc:#4f8cff; --ok:#22c55e; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif; background:var(--bg); color:var(--txt); }
  .wrap { max-width:1180px; margin:0 auto; padding:20px; }
  header { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:16px; flex-wrap:wrap; }
  h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.01em; }
  .pill { display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; background:#102218; border:1px solid #1f5134; color:#86efac; font-size:13px; font-weight:600; font-variant-numeric:tabular-nums; }
  .grid { display:grid; grid-template-columns:1fr 1fr 270px; gap:16px; align-items:start; }
  @media (max-width:980px){ .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px; }
  .card-title { display:flex; justify-content:space-between; align-items:center; font-size:13px; font-weight:600; color:var(--muted); margin-bottom:10px; }
  .stage { position:relative; width:100%; aspect-ratio:1/1; background:#06090f; border-radius:10px; overflow:hidden; border:1px solid #1e283b; }
  video, canvas { width:100%; height:100%; object-fit:cover; display:block; }
  #vid { transform:scaleX(-1); }
  .controls { display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; align-items:center; }
  button { cursor:pointer; border:none; border-radius:9px; padding:10px 14px; font-size:13px; font-weight:600; color:#fff; background:var(--acc); transition:opacity .15s; }
  button:hover { opacity:0.9; }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  button.sec { background:#233047; color:#dce7ff; }
  button.danger { background:#b91c1c; }
  input[type=text] { flex:1; min-width:220px; background:#0b1019; border:1px solid var(--border); color:var(--txt); border-radius:9px; padding:10px 12px; font-size:13px; outline:none; }
  input[type=text]:focus { border-color:var(--acc); }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  .chip { padding:5px 10px; border-radius:999px; background:#1b2538; border:1px solid #2b3a55; color:#cfe0ff; font-size:12px; cursor:pointer; }
  .chip:hover { border-color:var(--acc); }
  .kf-list { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:10px; }
  .kf-item { cursor:pointer; border:2px solid transparent; border-radius:10px; overflow:hidden; background:#0b1019; transition:border-color .15s; }
  .kf-item.active { border-color:var(--ok); }
  .kf-item img { width:100%; aspect-ratio:1/1; object-fit:cover; display:block; }
  .kf-lbl { font-size:11px; color:#cbd8f0; padding:5px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .status { font-size:12px; color:var(--muted); margin-top:8px; min-height:18px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>⚡ MemProp-ANE v3 — Live Apple M2 Neural Engine Webcam</h1>
      <div style="font-size:12px;color:var(--muted);margin-top:3px;">100% Local on Apple M2 • Single-call Fused DINOv2 + Coarse-to-Fine 384px Warp + ANE Decoder</div>
    </div>
    <div class="pill" id="hud">Idle • Click Start Webcam</div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="card-title"><span>Live Webcam Input (384×384, Mirrored)</span><span id="camState">Stopped</span></div>
      <div class="stage">
        <video id="vid" autoplay playsinline muted></video>
      </div>
      <div class="controls">
        <button id="btnStart">Start Live Webcam</button>
        <button id="btnStop" class="danger" disabled>Stop</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Live AI Edit — MemProp-ANE v3 (M2 ANE)</span><span id="aneMs">-- ms</span></div>
      <div class="stage">
        <canvas id="outCanvas" width="384" height="384"></canvas>
      </div>
      <div class="controls" style="margin-top:12px;">
        <input id="promptInput" type="text" value="make his hair bright silver" placeholder="Type any edit prompt for a new FLUX.2 keyframe..." />
        <button id="btnCapture" disabled>Capture &amp; Edit Keyframe (~12s)</button>
      </div>
      <div class="chips">
        <span class="chip" data-p="change his hair to bright vibrant red hair">Red Hair</span>
        <span class="chip" data-p="make his hair silver">Silver Hair</span>
        <span class="chip" data-p="put stylish black sunglasses on him">Sunglasses</span>
        <span class="chip" data-p="change his sweater to a bright blue denim jacket">Blue Denim Jacket</span>
        <span class="chip" data-p="change the background behind him to a glowing neon Tokyo street at night">Neon Tokyo BG</span>
      </div>
      <div class="status" id="editStatus">Tip: Preloaded keyframes work immediately when you click Start Live Webcam. Or capture a fresh keyframe in your current lighting!</div>
    </div>

    <div class="card">
      <div class="card-title"><span>Active Keyframe Memory (E₀)</span><span>Click to switch (0 ms)</span></div>
      <div class="kf-list" id="kfList"></div>
    </div>
  </div>
</div>

<canvas id="capCanvas" width="384" height="384" style="display:none;"></canvas>

<script>
const vid = document.getElementById('vid');
const capCanvas = document.getElementById('capCanvas');
const capCtx = capCanvas.getContext('2d');
const outCanvas = document.getElementById('outCanvas');
const outCtx = outCanvas.getContext('2d');
const hud = document.getElementById('hud');
const aneMsEl = document.getElementById('aneMs');
const camState = document.getElementById('camState');
const btnStart = document.getElementById('btnStart');
const btnStop = document.getElementById('btnStop');
const btnCapture = document.getElementById('btnCapture');
const promptInput = document.getElementById('promptInput');
const editStatus = document.getElementById('editStatus');
const kfList = document.getElementById('kfList');

let stream = null;
let running = false;
let fpsAvg = 0;

document.querySelectorAll('.chip').forEach(el => {
  el.addEventListener('click', () => { promptInput.value = el.dataset.p; });
});

async function refreshKeyframes() {
  const res = await fetch('/api/keyframes');
  const data = await res.json();
  kfList.innerHTML = '';
  for (const kf of data.keyframes) {
    const div = document.createElement('div');
    div.className = 'kf-item' + (kf.id === data.active_id ? ' active' : '');
    div.innerHTML = `<img src="/api/keyframe_img/${kf.id}?t=${Date.now()}" /><div class="kf-lbl">${kf.label}</div>`;
    div.onclick = async () => {
      await fetch('/api/select_keyframe', { method:'POST', body: JSON.stringify({id: kf.id}) });
      refreshKeyframes();
    };
    kfList.appendChild(div);
  }
}

function captureMirroredSquareBlob(quality = 0.80) {
  const vw = vid.videoWidth || 640, vh = vid.videoHeight || 480;
  const side = Math.min(vw, vh);
  const sx = (vw - side) / 2, sy = (vh - side) / 2;
  capCtx.save();
  capCtx.translate(384, 0);
  capCtx.scale(-1, 1);
  capCtx.drawImage(vid, sx, sy, side, side, 0, 0, 384, 384);
  capCtx.restore();
  return new Promise(resolve => capCanvas.toBlob(resolve, 'image/jpeg', quality));
}

async function pumpLoop() {
  while (running) {
    if (vid.readyState < 2) {
      await new Promise(r => setTimeout(r, 30));
      continue;
    }
    const t0 = performance.now();
    try {
      const blob = await captureMirroredSquareBlob(0.78);
      if (!blob || !running) break;
      const resp = await fetch('/api/frame', {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg' },
        body: blob
      });
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const aneMs = parseFloat(resp.headers.get('X-ANE-Ms') || '0');
      const outBlob = await resp.blob();
      const bmp = await createImageBitmap(outBlob);
      outCtx.drawImage(bmp, 0, 0, 384, 384);
      bmp.close();

      const dt = performance.now() - t0;
      const instFps = 1000 / Math.max(dt, 1);
      fpsAvg = fpsAvg ? (0.82 * fpsAvg + 0.18 * instFps) : instFps;
      hud.textContent = `⚡ ${fpsAvg.toFixed(1)} FPS live  •  ANE ${aneMs.toFixed(1)} ms  •  E2E ${dt.toFixed(0)} ms`;
      aneMsEl.textContent = `ANE ${aneMs.toFixed(1)} ms`;
    } catch (e) {
      console.error(e);
      await new Promise(r => setTimeout(r, 150));
    }
  }
}

btnStart.onclick = async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false });
    vid.srcObject = stream;
    await vid.play();
    running = true;
    fpsAvg = 0;
    btnStart.disabled = true;
    btnStop.disabled = false;
    btnCapture.disabled = false;
    camState.textContent = 'Live';
    pumpLoop();
  } catch (e) {
    alert('Camera access failed: ' + e.message);
  }
};

btnStop.onclick = () => {
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  vid.srcObject = null;
  btnStart.disabled = false;
  btnStop.disabled = true;
  btnCapture.disabled = true;
  camState.textContent = 'Stopped';
  hud.textContent = 'Stopped';
};

btnCapture.onclick = async () => {
  const prompt = promptInput.value.trim();
  if (!prompt) return;
  btnCapture.disabled = true;
  editStatus.textContent = 'Running FLUX.2 SparseEdit-MPP on your live snapshot (~12-18s on M2 GPU)...';
  try {
    const blob = await captureMirroredSquareBlob(0.95);
    const resp = await fetch('/api/capture_keyframe?prompt=' + encodeURIComponent(prompt), {
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: blob
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Edit failed');
    editStatus.textContent = `New keyframe ready in ${data.edit_sec}s! Now propagating live on M2 ANE.`;
    await refreshKeyframes();
  } catch (e) {
    editStatus.textContent = 'Error: ' + e.message;
  } finally {
    if (running) btnCapture.disabled = false;
  }
};

refreshKeyframes();
</script>
</body>
</html>
"""


ENGINE = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, content_type: str, body: bytes, extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
        elif self.path == "/api/keyframes":
            kfs = [{"id": k["id"], "label": k["label"]} for k in ENGINE.keyframes.values()]
            self._send(200, "application/json", json.dumps({"active_id": ENGINE.active_id, "keyframes": kfs}).encode())
        elif self.path.startswith("/api/keyframe_img/"):
            kid = self.path.split("/api/keyframe_img/", 1)[1].split("?", 1)[0]
            kf = ENGINE.keyframes.get(kid)
            if not kf:
                self._send(404, "text/plain", b"Not found")
            else:
                self._send(200, "image/jpeg", kf["thumb_jpeg"])
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n > 0 else b""
        if self.path == "/api/frame":
            out_jpeg, ane_ms = ENGINE.process_frame(body)
            self._send(200, "image/jpeg", out_jpeg, {"X-ANE-Ms": f"{ane_ms:.2f}"})
        elif self.path == "/api/select_keyframe":
            req = json.loads(body.decode("utf-8"))
            if req.get("id") in ENGINE.keyframes:
                ENGINE.active_id = req["id"]
            self._send(200, "application/json", json.dumps({"active_id": ENGINE.active_id}).encode())
        elif self.path.startswith("/api/capture_keyframe"):
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            prompt = (q.get("prompt", [""])[0] or "").strip()
            try:
                res = ENGINE.capture_and_edit(body, prompt)
                self._send(200, "application/json", json.dumps(res).encode())
            except Exception as e:
                self._send(500, "application/json", json.dumps({"error": str(e)}).encode())
        else:
            self._send(404, "text/plain", b"Not found")


def main():
    global ENGINE
    ENGINE = LiveEngine()
    port = int(os.environ.get("PORT", "7860"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"\nLIVE WEBCAM STUDIO READY -> http://127.0.0.1:{port}\n", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
