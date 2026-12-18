"""FLUX.2-klein-4B SparseEdit-MPP vs Dense FLUX.2 vs Ideogram 4.6 — 10-Image Mac Benchmark Studio.

Features:
  - 10 curated diverse real photos (click to load + per-image suggested edits) + Upload Photo + Webcam Snapshot
  - Auto Step-0 Flow-Delta Edit Map (zero external segmenter!)
  - Side-by-side comparison across:
      1. FLUX.2-klein-4B SparseEdit-MPP (Metal 4 MPP + Qwen3 Prompt Cache)
      2. Dense FLUX.2-klein-4B Baseline (100% tokens)
      3. Ideogram 4.6 Realtime (9.28B Q4_K_M + 2-Step DMD2 LoRA via local sd-server Metal)
  - 16 GB RAM-safe exclusive backend switching (cleanly unloads FLUX.2 before loading Ideogram 4.6 and vice versa)
  - Live stage progress indicator, Unedited Background PSNR (dB) on the exact same edit mask, and Benchmark History Table!

Run:
  /Volumes/SSD/cpugen/weight-compiled-dit/.venv/bin/python /Volumes/SSD/cpugen/keyprop-edge/demo/sparse_edit_studio.py
Open:
  http://localhost:7860
"""
import base64
import io
import json
import os
import re
import struct
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

ROOT = Path("/Volumes/SSD/cpugen/keyprop-edge")
SAMPLES_DIR = ROOT / "demo" / "samples_10"
OUT_DIR = ROOT / "demo" / "sparse_edit_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# FLUX.2-klein-4B Metal 4 MPP
IRIS_BIN = "/Volumes/SSD/cpugen/webui/iris_compiled"
FLUX_DIR = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b"
SQ8_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_dit.mx48"
LR_BIN = "/Volumes/SSD/cpugen/webui/flux_klein_4b_sgl19_only.bin"

# Ideogram 4.6 Realtime (2-Step DMD2 LoRA via sd-server Metal)
SD_SERVER_BIN = "/Volumes/SSD/cpugen/webui/sd.cpp/build/bin/sd-server"
IDEO_DIT = "/Volumes/SSD/cpugen/webui/models/ideogram46/ideogram_4.6-Q4_K_M.gguf"
IDEO_LLM = "/Volumes/SSD/cpugen/webui/models/ideogram46/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
IDEO_VAE = "/Volumes/SSD/cpugen/iris.c/flux-klein-4b/vae/diffusion_pytorch_model.safetensors"
IDEO_LORA_DIR = "/Volumes/SSD/cpugen/webui/models/ideogram46/loras"
IDEO_DMD2_LORA = "ideogram46_dmd2_2steps_sdcpp.safetensors"
SD_PORT = 7861

SAMPLES = [
    {
        "id": "01_portrait_webcam.png",
        "title": "1. Portrait",
        "prompts": [
            "put stylish black sunglasses on him",
            "change his hair to bright vibrant red hair",
            "change his sweater to a bright blue denim jacket",
        ],
    },
    {
        "id": "02_cat_girl.png",
        "title": "2. Kid & Cat",
        "prompts": [
            "turn the cat into a fluffy orange tabby cat",
            "change the child's hair to bright red hair",
            "change her floral shirt to a bright blue sweater",
        ],
    },
    {
        "id": "03_classic_car.png",
        "title": "3. Vintage Car",
        "prompts": [
            "change the black vintage car to glossy Ferrari red",
            "change the driver's blue shirt to bright yellow",
            "change the car body to shimmering metallic gold",
        ],
    },
    {
        "id": "04_blackswan.png",
        "title": "4. Black Swan",
        "prompts": [
            "change the black swan into a pure white swan",
            "change the swan's feathers to bright golden yellow",
            "change the water to crystal clear turquoise blue",
        ],
    },
    {
        "id": "05_breakdance.png",
        "title": "5. Breakdancer",
        "prompts": [
            "change the breakdancer's hoodie to a bright blue denim jacket",
            "change his pants to bright crimson red joggers",
            "make his sneakers glowing neon green",
        ],
    },
    {
        "id": "06_dog.png",
        "title": "6. Dog",
        "prompts": [
            "put cool black sunglasses on the dog",
            "put a bright red bandana around the dog's neck",
            "change the dog's fur to pure snowy white",
        ],
    },
    {
        "id": "07_bear.png",
        "title": "7. Brown Bear",
        "prompts": [
            "change the brown bear into a white polar bear",
            "put a knitted bright red scarf around the bear's neck",
            "cover the gray rocks in fresh white snow",
        ],
    },
    {
        "id": "08_bus.png",
        "title": "8. City Bus",
        "prompts": [
            "change the bus to a bright red London bus",
            "change the bus to metallic royal blue",
            "change the sky to a dramatic glowing orange sunset",
        ],
    },
    {
        "id": "09_park_walk.png",
        "title": "9. Park Walk",
        "prompts": [
            "change the woman's dress to a bright red leather jacket",
            "change her dress to shimmering golden silk",
            "put a straw sun hat on her head",
        ],
    },
    {
        "id": "10_india.png",
        "title": "10. Fashion",
        "prompts": [
            "change her dress to shimmering royal blue silk",
            "change her dress to emerald green and gold silk",
            "put stylish gold sunglasses on her",
        ],
    },
]


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def compute_bg_psnr(src_im: Image.Image, ed_im: Image.Image, mask_up: np.ndarray | None) -> float:
    if ed_im.size != src_im.size:
        ed_im = ed_im.resize(src_im.size, Image.LANCZOS)
    a = np.asarray(src_im, dtype=np.float32) / 255.0
    b = np.asarray(ed_im, dtype=np.float32) / 255.0
    if mask_up is not None:
        bg = ~mask_up
        if bg.sum() > 100:
            mse = float(np.mean((a[bg] - b[bg]) ** 2))
            return round(10.0 * float(np.log10(1.0 / max(mse, 1e-8))), 2)
    mse = float(np.mean((a - b) ** 2))
    return round(10.0 * float(np.log10(1.0 / max(mse, 1e-8))), 2)


def render_edit_map_overlay(src_im: Image.Image, dump_path: Path) -> tuple[bytes, np.ndarray | None]:
    w, h = src_im.size
    if not dump_path.exists():
        buf = io.BytesIO()
        src_im.save(buf, format="JPEG", quality=86)
        return buf.getvalue(), None
    raw = dump_path.read_bytes()
    if len(raw) < 8:
        buf = io.BytesIO()
        src_im.save(buf, format="JPEG", quality=86)
        return buf.getvalue(), None
    gh, gw = struct.unpack("<ii", raw[:8])
    n = gh * gw
    if len(raw) < 8 + n * 4 + n:
        buf = io.BytesIO()
        src_im.save(buf, format="JPEG", quality=86)
        return buf.getvalue(), None
    delta = np.frombuffer(raw[8 : 8 + n * 4], dtype=np.float32).reshape(gh, gw)
    mask = np.frombuffer(raw[8 + n * 4 : 8 + n * 4 + n], dtype=np.uint8).reshape(gh, gw)

    d_lo, d_hi = np.percentile(delta, 10), max(np.percentile(delta, 98), 1e-4)
    dn = np.clip((delta - d_lo) / (d_hi - d_lo + 1e-6), 0.0, 1.0)
    r = np.clip(0.25 + 1.45 * dn, 0.0, 1.0)
    g = np.clip(0.08 + 1.15 * np.maximum(dn - 0.25, 0.0), 0.0, 1.0)
    b = np.clip(0.45 * (1.0 - dn) + 0.15, 0.0, 1.0)
    heat = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    heat_im = Image.fromarray(heat).resize((w, h), Image.NEAREST)

    mask_up = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 127
    src_arr = np.asarray(src_im, dtype=np.float32)
    heat_arr = np.asarray(heat_im, dtype=np.float32)

    blend = np.where(mask_up[..., None], 0.45 * src_arr + 0.55 * heat_arr, 0.55 * src_arr + 0.45 * heat_arr * 0.45)
    pad = np.pad(mask_up, 2, mode="edge")
    eroded = pad[2:-2, 2:-2] & pad[1:-3, 2:-2] & pad[3:-1, 2:-2] & pad[2:-2, 1:-3] & pad[2:-2, 3:-1]
    blend[mask_up & (~eroded)] = np.array([74, 245, 160], dtype=np.float32)

    out_im = Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out_im.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), mask_up


class MultiBackendStudio:
    """Exclusive RAM-safe manager for FLUX.2-klein-4B (iris_compiled) and Ideogram 4.6 (sd-server)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.flux_proc = None
        self.ideo_proc = None
        self.ideo_base = f"http://127.0.0.1:{SD_PORT}"
        self.ideo_stop_reader = False
        self.ideo_timings = {"vae_enc_s": 0.0, "encode_s": 0.0, "dit_s": 0.0, "vae_dec_s": 0.0}
        self.status_text = "Starting FLUX.2-klein-4B..."
        self.active_backend = "none"
        self._ensure_flux()
        self.status_text = "Ready (FLUX.2 SparseEdit-MPP loaded)"

    # ---------- Exclusive Lifecycle Management (16 GB RAM Safe) ----------

    def _stop_flux(self):
        if self.flux_proc is not None:
            print("[studio] Stopping FLUX.2 (iris_compiled) to free RAM...", flush=True)
            try:
                self.flux_proc.terminate()
                self.flux_proc.wait(timeout=5)
            except Exception:
                try:
                    self.flux_proc.kill()
                    self.flux_proc.wait(timeout=3)
                except Exception:
                    pass
            self.flux_proc = None
        if self.active_backend == "flux":
            self.active_backend = "none"

    def _stop_ideogram(self):
        self.ideo_stop_reader = True
        if self.ideo_proc is not None:
            print("[studio] Stopping Ideogram 4.6 (sd-server) to free RAM...", flush=True)
            try:
                self.ideo_proc.terminate()
                self.ideo_proc.wait(timeout=5)
            except Exception:
                try:
                    self.ideo_proc.kill()
                    self.ideo_proc.wait(timeout=3)
                except Exception:
                    pass
            self.ideo_proc = None
        if self.active_backend == "ideogram":
            self.active_backend = "none"

    def _ensure_flux(self):
        if self.flux_proc is not None and self.flux_proc.poll() is None:
            self.active_backend = "flux"
            return
        self._stop_ideogram()
        self.status_text = "Loading FLUX.2-klein-4B SparseEdit-MPP..."
        env = os.environ.copy()
        env.update({
            "IRIS_SQ4": "1",
            "IRIS_DIT_BF16": "0",
            "IRIS_SQ8": "1",
            "IRIS_DIT_SQ8": SQ8_BIN,
            "IRIS_SQ4_KERNEL": "mpp",
            "IRIS_LR_BIN": LR_BIN,
            "IRIS_LR_SGL19": "1",
            "IRIS_TXT_TRIM": "64",
            "IRIS_TROUGH_MODE": "0",
            "IRIS_SPARSE_EDIT": "1",
            "IRIS_SPARSE_START_STEP": "1",
            "IRIS_SPARSE_KV_MODE": "0",
            "IRIS_SPARSE_TOP_PCT": "0",
            "IRIS_SPARSE_ALPHA": "0.25",
            "IRIS_SPARSE_DILATE": "1",
            "IRIS_SPARSE_SNAP": "1",
            "IRIS_SPARSE_TEMPORAL": "0",
            "IRIS_TIMING": "1",
        })
        print("[studio] Launching FLUX.2-klein-4B SparseEdit-MPP Metal 4 engine...", flush=True)
        self.flux_proc = subprocess.Popen(
            [IRIS_BIN, "-d", FLUX_DIR, "--serve", "-v", "--no-license-info"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        while True:
            line = self.flux_proc.stderr.readline()
            if not line:
                raise RuntimeError("iris_compiled exited on startup")
            if "SERVE READY" in line:
                self.active_backend = "flux"
                print("[studio] FLUX.2-klein-4B SparseEdit-MPP READY!", flush=True)
                break

    def _ideo_log_reader(self, proc):
        for raw in proc.stdout:
            if self.ideo_stop_reader:
                break
            line = raw.strip()
            if not line:
                continue
            if any(k in line for k in ("completed in", "[E]", "LoRA", "listening")):
                print(f"[ideogram46] {line}", flush=True)
            for key, pat in (
                ("vae_enc_s", r"vae_encode completed in ([0-9.]+)\s*(ms|s)"),
                ("encode_s", r"encode_prompt completed in ([0-9.]+)\s*(ms|s)"),
                ("dit_s", r"sample completed in ([0-9.]+)\s*(ms|s)"),
                ("vae_dec_s", r"vae_decode completed in ([0-9.]+)\s*(ms|s)"),
            ):
                m = re.search(pat, line)
                if m:
                    val = float(m.group(1))
                    if m.group(2) == "ms":
                        val /= 1000.0
                    self.ideo_timings[key] = round(val, 2)

    def _ensure_ideogram(self):
        if self.ideo_proc is not None and self.ideo_proc.poll() is None:
            self.active_backend = "ideogram"
            return
        self._stop_flux()
        self.status_text = "Loading Ideogram 4.6 (9.28B Q4 + 2-Step DMD2 LoRA)..."
        self.ideo_stop_reader = False
        cmd = [
            SD_SERVER_BIN,
            "--listen-ip", "127.0.0.1",
            "--listen-port", str(SD_PORT),
            "--diffusion-model", IDEO_DIT,
            "--llm", IDEO_LLM,
            "--vae", IDEO_VAE,
            "--lora-model-dir", IDEO_LORA_DIR,
            "--lora-apply-mode", "forward",
            "--mmap",
            "--attn-type", "off,diffusion=flash",
            "--cfg-scale", "1.0",
            "--steps", "2",
            "--weight-residency-ttl", "0",
            "--conditioning-cache-size", "16",
            "-v",
        ]
        print("[studio] Launching Ideogram 4.6 Realtime (sd-server Metal)...", flush=True)
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        self.ideo_proc = proc
        threading.Thread(target=self._ideo_log_reader, args=(proc,), daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < 60:
            if proc.poll() is not None:
                raise RuntimeError(f"sd-server exited early (rc={proc.returncode})")
            try:
                st, _ = http_json(f"{self.ideo_base}/sdcpp/v1/models/status", timeout=2.0)
                if st == 200:
                    self.active_backend = "ideogram"
                    print(f"[studio] Ideogram 4.6 sd-server READY in {time.time()-t0:.2f}s!", flush=True)
                    return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Timed out starting Ideogram 4.6 sd-server")

    # ---------- FLUX.2 Runner ----------

    def _flux_cmd(self, s: str):
        self.flux_proc.stdin.write(s + "\n")
        self.flux_proc.stdin.flush()
        while True:
            line = self.flux_proc.stderr.readline()
            if not line:
                raise RuntimeError(f"iris_compiled died on cmd: {s}")
            if "SET OK" in line:
                return

    def _run_flux_once(
        self, src_im: Image.Image, in_p: Path, prompt: str, size: int, steps: int,
        seed: int, sparse: bool, alpha: float, ref_mask_for_psnr: np.ndarray | None = None
    ) -> dict:
        self._ensure_flux()
        label = "FLUX.2 SparseEdit-MPP" if sparse else "Dense FLUX.2 (100%)"
        self.status_text = f"Running {label} ({size}px, {steps} steps)..."
        ts = int(time.time() * 1000)
        tag = "sparse" if sparse else "dense"
        out_p = OUT_DIR / f"{tag}_{ts}.png"
        dump_p = OUT_DIR / f"map_{ts}.bin"

        self._flux_cmd(f"SET IRIS_SPARSE_EDIT={'1' if sparse else '0'}")
        self._flux_cmd(f"SET IRIS_SPARSE_ALPHA={alpha:.2f}")
        self._flux_cmd("SET IRIS_SPARSE_TEMPORAL=0")
        if sparse:
            self._flux_cmd(f"SET IRIS_SPARSE_DUMP={dump_p}")
        else:
            self._flux_cmd("UNSET IRIS_SPARSE_DUMP")
        self._flux_cmd(f"REF {in_p}")

        self.flux_proc.stdin.write(f"{seed}\t{steps}\t{size}\t{size}\t{out_p}\t{prompt}\n")
        self.flux_proc.stdin.flush()

        stats = {
            "mode": "SparseEdit-MPP" if sparse else "Dense FLUX.2",
            "prompt_cache_hit": False,
            "active_pct": 100.0 if not sparse else 0.0,
            "token_cut": 1.0,
            "dit_sec": 0.0,
            "total_sec": 0.0,
            "step_ms": [],
        }
        while True:
            line = self.flux_proc.stderr.readline()
            if not line:
                raise RuntimeError("iris_compiled died mid-edit")
            if "Prompt cache HIT" in line:
                stats["prompt_cache_hit"] = True
            m_act = re.search(r"active=(\d+)/(\d+)\s+\(([0-9.]+)%\).*?([0-9.]+)x\s+(?:token\s+)?cut", line)
            if m_act:
                stats["active_pct"] = float(m_act.group(3))
                stats["token_cut"] = float(m_act.group(4))
            m_st = re.search(r"Step\s+(\d+):\s+([0-9.]+)\s+ms", line)
            if m_st:
                st_idx = int(m_st.group(1))
                st_ms = round(float(m_st.group(2)), 1)
                stats["step_ms"].append(st_ms)
                self.status_text = f"{label}: Step {st_idx}/{steps} done ({st_ms/1000:.2f}s)..."
            m_tot = re.search(r"Total denoising:\s+[0-9.]+\s+ms\s+\(([0-9.]+)\s+s\)", line)
            if m_tot:
                stats["dit_sec"] = float(m_tot.group(1))
            m_done = re.search(r"SERVE DONE (\d+) ([0-9.]+)", line)
            if m_done:
                rc = int(m_done.group(1))
                stats["total_sec"] = float(m_done.group(2))
                if rc != 0:
                    raise RuntimeError(f"FLUX.2 edit failed rc={rc}")
                break

        ed_im = Image.open(out_p).convert("RGB")
        map_jpg, mask_up = (render_edit_map_overlay(src_im, dump_p) if sparse else (None, ref_mask_for_psnr))
        use_mask = mask_up if mask_up is not None else ref_mask_for_psnr
        uned_psnr = compute_bg_psnr(src_im, ed_im, use_mask) if use_mask is not None else 0.0

        out_buf = io.BytesIO()
        ed_im.save(out_buf, format="JPEG", quality=93)
        try:
            dump_p.unlink(missing_ok=True)
        except Exception:
            pass

        return {
            **stats,
            "unedited_psnr_db": uned_psnr,
            "out_b64": base64.b64encode(out_buf.getvalue()).decode("ascii"),
            "map_b64": base64.b64encode(map_jpg).decode("ascii") if map_jpg else None,
            "_mask": mask_up,
        }

    # ---------- Ideogram 4.6 Runner ----------

    def _run_ideogram_once(
        self, src_im: Image.Image, prompt: str, size: int, ideo_steps: int,
        seed: int, ref_mask_for_psnr: np.ndarray | None = None
    ) -> dict:
        self._ensure_ideogram()
        self.ideo_timings = {"vae_enc_s": 0.0, "encode_s": 0.0, "dit_s": 0.0, "vae_dec_s": 0.0}
        use_dmd2 = ideo_steps <= 4
        mode_label = f"Ideogram 4.6 ({ideo_steps}s DMD2)" if use_dmd2 else f"Ideogram 4.6 ({ideo_steps}s Base)"
        self.status_text = f"Running {mode_label} ({size}px)..."

        buf = io.BytesIO()
        src_im.save(buf, format="PNG")
        ref_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        body = {
            "prompt": prompt,
            "negative_prompt": "",
            "width": size,
            "height": size,
            "seed": int(seed),
            "batch_count": 1,
            "ref_images": [ref_b64],
            "lora": (
                [{"path": IDEO_DMD2_LORA, "multiplier": 1.0, "is_high_noise": False}]
                if use_dmd2 else []
            ),
            "sample_params": {
                "sample_method": "euler",
                "scheduler": "logit_normal",
                "sample_steps": int(ideo_steps),
                "guidance": {"txt_cfg": 1.0},
            },
            "cache_mode": "disabled",
            "output_format": "png",
        }

        t0 = time.time()
        st, resp = http_json(f"{self.ideo_base}/sdcpp/v1/img_gen", payload=body, timeout=60.0)
        if st not in (200, 202) or "id" not in resp:
            raise RuntimeError(f"Ideogram sd-server rejected job: {resp}")
        jid = resp["id"]
        job_url = f"{self.ideo_base}/sdcpp/v1/jobs/{jid}"

        while True:
            time.sleep(0.5)
            _, job = http_json(job_url, timeout=180.0)
            prog = job.get("progress") or {}
            stage = prog.get("stage") or ""
            if stage == "conditioning":
                self.status_text = f"{mode_label}: Encoding prompt (Qwen3-VL-8B)..."
            elif stage == "sampling":
                c = prog.get("completed")
                tot = prog.get("total")
                if c is not None and tot:
                    self.status_text = f"{mode_label}: Denoising step {c}/{tot}..."
                else:
                    self.status_text = f"{mode_label}: Loading 9.28B weights & denoising..."
            elif stage == "vae_decode":
                self.status_text = f"{mode_label}: Decoding VAE..."
            elif stage == "vae_encode":
                self.status_text = f"{mode_label}: Encoding reference image..."

            jst = job.get("status", "")
            if jst == "completed":
                break
            elif jst in ("failed", "cancelled"):
                err = job.get("error") or {}
                raise RuntimeError(err.get("message") or f"Ideogram job {jst}")

        wall_s = round(time.time() - t0, 2)
        images = (job.get("result") or {}).get("images") or []
        if not images or not images[0].get("b64_json"):
            raise RuntimeError("Ideogram returned no image")

        raw_png = base64.b64decode(images[0]["b64_json"])
        out_p = OUT_DIR / f"ideo_{int(time.time()*1000)}.png"
        out_p.write_bytes(raw_png)

        ed_im = Image.open(io.BytesIO(raw_png)).convert("RGB")
        uned_psnr = compute_bg_psnr(src_im, ed_im, ref_mask_for_psnr) if ref_mask_for_psnr is not None else 0.0

        out_buf = io.BytesIO()
        ed_im.save(out_buf, format="JPEG", quality=93)

        enc_s = self.ideo_timings["encode_s"]
        dit_s = self.ideo_timings["dit_s"]
        vae_s = round(self.ideo_timings["vae_enc_s"] + self.ideo_timings["vae_dec_s"], 2)
        if dit_s <= 0.0:
            dit_s = round(max(wall_s - enc_s - vae_s, 0.0), 2)

        return {
            "mode": mode_label,
            "steps": ideo_steps,
            "active_pct": 100.0,
            "token_cut": 1.0,
            "encode_sec": enc_s,
            "dit_sec": dit_s,
            "vae_sec": vae_s,
            "total_sec": wall_s,
            "unedited_psnr_db": uned_psnr,
            "out_b64": base64.b64encode(out_buf.getvalue()).decode("ascii"),
        }

    # ---------- Unified Edit API ----------

    def edit(
        self, img_bytes: bytes, prompt: str, size: int = 384, steps: int = 3,
        ideo_steps: int = 2, seed: int = 42, alpha: float = 0.25,
        mode: str = "sparse"
    ) -> dict:
        prompt = prompt.replace("\t", " ").replace("\n", " ").strip()
        if not prompt:
            raise ValueError("Empty prompt")
        size = 512 if int(size) >= 512 else 384
        steps = max(2, min(4, int(steps)))
        ideo_steps = max(2, min(12, int(ideo_steps)))
        alpha = max(0.10, min(0.45, float(alpha)))

        with self.lock:
            ts = int(time.time() * 1000)
            in_p = OUT_DIR / f"in_{ts}.png"
            src_im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((size, size), Image.LANCZOS)
            src_im.save(in_p)

            res = {
                "ok": True,
                "prompt": prompt,
                "size": size,
                "steps": steps,
                "ideo_steps": ideo_steps,
                "seed": seed,
                "alpha": alpha,
                "mode": mode,
                "sparse": None,
                "dense": None,
                "ideogram": None,
                "dit_speedup_vs_dense": None,
                "dit_speedup_vs_ideo": None,
                "total_speedup_vs_ideo": None,
            }

            mask = None
            try:
                # Run FLUX.2 models first while iris_compiled is resident in RAM
                if mode in ("sparse", "compare_dense", "compare_ideo", "compare_all"):
                    sp = self._run_flux_once(src_im, in_p, prompt, size, steps, seed, sparse=True, alpha=alpha)
                    mask = sp.pop("_mask")
                    res["sparse"] = sp

                if mode in ("compare_dense", "compare_all"):
                    dn = self._run_flux_once(
                        src_im, in_p, prompt, size, steps, seed, sparse=False, alpha=alpha, ref_mask_for_psnr=mask
                    )
                    dn.pop("_mask", None)
                    res["dense"] = dn
                    if res["sparse"] and res["sparse"]["dit_sec"] > 0.01:
                        res["dit_speedup_vs_dense"] = round(dn["dit_sec"] / res["sparse"]["dit_sec"], 2)

                # Then switch exclusively to Ideogram 4.6 (frees FLUX.2 RAM cleanly!)
                if mode in ("ideo_only", "compare_ideo", "compare_all"):
                    ig = self._run_ideogram_once(src_im, prompt, size, ideo_steps, seed, ref_mask_for_psnr=mask)
                    res["ideogram"] = ig
                    if res["sparse"] and res["sparse"]["dit_sec"] > 0.01:
                        res["dit_speedup_vs_ideo"] = round(ig["dit_sec"] / res["sparse"]["dit_sec"], 2)
                        res["total_speedup_vs_ideo"] = round(ig["total_sec"] / max(res["sparse"]["total_sec"], 0.01), 2)
            finally:
                self.status_text = f"Ready ({'FLUX.2' if self.active_backend == 'flux' else 'Ideogram 4.6'} loaded)"

            return res


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>FLUX.2 SparseEdit-MPP vs Ideogram 4.6 — 10-Image Mac Studio</title>
<style>
  :root { --bg:#090d14; --card:#121824; --border:#233048; --txt:#edf3ff; --muted:#8fa2c4; --acc:#4f8cff; --ok:#22c55e; --gold:#f59e0b; --purp:#a855f7; --teal:#0d9488; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif; background:var(--bg); color:var(--txt); }
  .wrap { max-width:1440px; margin:0 auto; padding:16px 20px 36px; }
  header { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; flex-wrap:wrap; }
  h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.01em; }
  .sub { font-size:12px; color:var(--muted); margin-top:3px; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; }
  .pill { padding:6px 11px; border-radius:999px; background:#142033; border:1px solid #294168; color:#cfe2ff; font-size:12px; font-weight:600; font-variant-numeric:tabular-nums; }
  .pill.ok { background:#0f2419; border-color:#1f5838; color:#86efac; }
  .pill.gold { background:#271e0d; border-color:#614718; color:#fcd34d; }
  .pill.purp { background:#241335; border-color:#5b2b8a; color:#d8b4fe; }

  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:13px; }
  .strip-hdr { display:flex; align-items:center; justify-content:space-between; margin-bottom:9px; gap:10px; flex-wrap:wrap; }
  .strip-title { font-size:13px; font-weight:600; color:#cfe0ff; }
  .sample-grid { display:grid; grid-template-columns:repeat(10, 1fr); gap:8px; }
  @media (max-width:1100px){ .sample-grid { grid-template-columns:repeat(5, 1fr); } }
  .sitem { cursor:pointer; border:2px solid #223047; border-radius:10px; overflow:hidden; background:#090e16; transition:transform .12s, border-color .12s; }
  .sitem:hover { transform:translateY(-2px); border-color:#4f8cff; }
  .sitem.active { border-color:var(--ok); box-shadow:0 0 0 2px rgba(34,197,94,0.25); }
  .sitem img { width:100%; aspect-ratio:1/1; object-fit:cover; display:block; }
  .sitem .slbl { font-size:11px; color:#c8d8f4; padding:4px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; text-align:center; }

  .stage { display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; margin-top:14px; }
  .stage.four { grid-template-columns:repeat(4, 1fr); }
  .stage.five { grid-template-columns:repeat(3, 1fr); }
  @media (max-width:960px){ .stage, .stage.four, .stage.five { grid-template-columns:1fr; } }
  .ctitle { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:12.5px; font-weight:600; color:var(--muted); margin-bottom:8px; }
  .ctitle .badge-sp { color:#86efac; }
  .ctitle .badge-dn { color:#fcd34d; }
  .ctitle .badge-ig { color:#d8b4fe; }
  .box { position:relative; width:100%; aspect-ratio:1/1; background:#05080d; border-radius:10px; overflow:hidden; border:1px solid #1d2739; display:flex; align-items:center; justify-content:center; }
  .box img, .box video { width:100%; height:100%; object-fit:cover; display:block; }
  #vid { transform:scaleX(-1); }
  .placeholder { color:#5a6e8e; font-size:13px; text-align:center; padding:18px; line-height:1.5; }
  .spinner { position:absolute; inset:0; background:rgba(6,9,15,0.78); display:none; align-items:center; justify-content:center; flex-direction:column; gap:8px; font-size:13px; color:#e6f0ff; font-weight:600; text-align:center; padding:16px; }
  .spinner.show { display:flex; }

  .bar { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  input[type=text] { flex:1; min-width:260px; background:#0a0f18; border:1px solid var(--border); color:var(--txt); border-radius:10px; padding:11px 13px; font-size:14px; outline:none; }
  input[type=text]:focus { border-color:var(--acc); }
  select { background:#0a0f18; border:1px solid var(--border); color:var(--txt); border-radius:9px; padding:7px 9px; font-size:12px; }
  button { cursor:pointer; border:none; border-radius:9px; padding:10px 13px; font-size:12.5px; font-weight:600; color:#fff; background:var(--acc); transition:opacity .15s; white-space:nowrap; }
  button:hover { opacity:.9; }
  button:disabled { opacity:.4; cursor:not-allowed; }
  button.sec { background:#223047; color:#dce7ff; }
  button.gold { background:#b45309; }
  button.purp { background:#7e22ce; }
  button.teal { background:#0f766e; }
  .chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }
  .chip { padding:5px 11px; border-radius:999px; background:#1a2436; border:1px solid #2b3c5a; color:#d5e4ff; font-size:12px; cursor:pointer; }
  .chip:hover { border-color:var(--acc); }
  .opts { display:flex; gap:13px; align-items:center; flex-wrap:wrap; margin-top:11px; font-size:12px; color:var(--muted); }

  table { width:100%; border-collapse:collapse; margin-top:10px; font-size:12px; font-variant-numeric:tabular-nums; }
  th, td { padding:7px 9px; border-bottom:1px solid #1d2739; text-align:left; }
  th { color:var(--muted); font-weight:600; }
  td.num { text-align:right; }
  .tag-ok { color:#86efac; font-weight:600; }
  .tag-gold { color:#fcd34d; font-weight:600; }
  .tag-purp { color:#d8b4fe; font-weight:600; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>🎯 FLUX.2 SparseEdit-MPP vs Ideogram 4.6 — Interactive Mac Benchmark Studio</h1>
      <div class="sub">100% Local on Apple M2 (16 GB RAM-Safe Exclusive Switching) • Compare FLUX.2 SparseEdit-MPP, Dense FLUX.2, and Ideogram 4.6 (2-Step DMD2) side-by-side</div>
    </div>
    <div class="badges">
      <div class="pill ok" id="bTime">Ready</div>
      <div class="pill" id="bActive">Active: --%</div>
      <div class="pill gold" id="bPsnr">Unedited Lock: -- dB</div>
      <div class="pill purp" id="bIdeo">vs Ideogram: --</div>
    </div>
  </header>

  <div class="card">
    <div class="strip-hdr">
      <div class="strip-title">Pick an Image to Edit (10 Real Photos)</div>
      <div class="bar">
        <button id="btnUpload" class="sec" style="padding:7px 12px;font-size:12px;">Upload Your Photo</button>
        <input id="fileIn" type="file" accept="image/*" style="display:none;" />
        <button id="btnCamSnap" class="sec" style="padding:7px 12px;font-size:12px;">Snap From Webcam</button>
      </div>
    </div>
    <div class="sample-grid" id="sampleGrid"></div>
  </div>

  <div class="card" style="margin-top:14px;">
    <div class="bar">
      <input id="promptIn" type="text" placeholder="Type any text edit (Cmd/Ctrl + Enter)..." />
      <button id="btnSparse">SparseEdit-MPP (Cmd+Enter)</button>
      <button id="btnCompareDense" class="gold">vs Dense FLUX.2</button>
      <button id="btnCompareIdeo" class="purp">vs Ideogram 4.6 ★</button>
      <button id="btnCompareAll" class="teal">Compare ALL 3</button>
    </div>
    <div class="chips" id="chipBox"></div>
    <div class="opts">
      <span>Resolution:
        <select id="selSize">
          <option value="384" selected>384×384 (Fast ★)</option>
          <option value="512">512×512 (Studio HD)</option>
        </select>
      </span>
      <span>FLUX.2 Steps:
        <select id="selSteps">
          <option value="3" selected>3 Steps (Fast ★)</option>
          <option value="4">4 Steps (Max Detail)</option>
        </select>
      </span>
      <span>Ideogram 4.6 Steps:
        <select id="selIdeoSteps">
          <option value="2" selected>2 Steps (DMD2 Realtime ★)</option>
          <option value="4">4 Steps (DMD2 Detail)</option>
          <option value="8">8 Steps (Base Q4)</option>
        </select>
      </span>
      <span>Sparse Alpha:
        <input id="rngAlpha" type="range" min="0.15" max="0.40" step="0.05" value="0.25" style="vertical-align:middle;width:82px;" />
        <b id="alphaVal" style="color:#edf3ff;">0.25</b>
      </span>
      <span>Seed:
        <input id="seedIn" type="number" value="42" style="width:62px;background:#0a0f18;border:1px solid var(--border);color:#fff;border-radius:7px;padding:5px 7px;font-size:12px;" />
      </span>
      <span id="stepDetail" style="margin-left:auto;color:#93c5fd;"></span>
    </div>
  </div>

  <div class="stage" id="stageGrid">
    <div class="card">
      <div class="ctitle"><span>1. Original Image</span><span id="srcLbl">--</span></div>
      <div class="box">
        <img id="srcImg" />
        <video id="vid" autoplay playsinline muted style="display:none;"></video>
      </div>
    </div>

    <div class="card">
      <div class="ctitle"><span>2. Auto Step-0 Edit Map (Zero Segmenter)</span><span id="mapLbl">--</span></div>
      <div class="box">
        <img id="mapImg" style="display:none;" />
        <div id="mapHint" class="placeholder">Green contour = active tokens denoised by FLUX.2.<br/>Dark region = analytically locked to original pixels.</div>
      </div>
    </div>

    <div class="card">
      <div class="ctitle"><span class="badge-sp">3. FLUX.2 SparseEdit-MPP</span><span id="spLbl">--</span></div>
      <div class="box">
        <img id="spImg" style="display:none;" />
        <div id="spHint" class="placeholder">Click <b>SparseEdit-MPP</b> or <b>vs Ideogram 4.6 ★</b> above.</div>
        <div id="spinSp" class="spinner"><div id="spinSpTxt">Running FLUX.2 SparseEdit-MPP...</div></div>
      </div>
    </div>

    <div class="card" id="denseCard" style="display:none;">
      <div class="ctitle"><span class="badge-dn">4. Dense FLUX.2 Baseline (100% tokens)</span><span id="dnLbl">--</span></div>
      <div class="box">
        <img id="dnImg" style="display:none;" />
        <div id="spinDn" class="spinner"><div id="spinDnTxt">Waiting for Dense FLUX.2...</div></div>
      </div>
    </div>

    <div class="card" id="ideoCard" style="display:none;">
      <div class="ctitle"><span class="badge-ig">Ideogram 4.6 Realtime (9.28B Q4 + DMD2)</span><span id="igLbl">--</span></div>
      <div class="box">
        <img id="igImg" style="display:none;" />
        <div id="spinIg" class="spinner"><div id="spinIgTxt">Waiting for Ideogram 4.6...</div></div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-top:14px;">
    <div class="strip-hdr" style="margin-bottom:4px;">
      <div class="strip-title">Live Speed &amp; Quality Benchmark Log (Apple M2 • Same Image, Prompt &amp; Seed)</div>
      <span style="font-size:11.5px;color:var(--muted);">Unedited PSNR is measured for ALL models on the exact same Step-0 background mask so face/BG lock is apples-to-apples!</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Image</th>
          <th>Prompt</th>
          <th>Model / Mode</th>
          <th>Res / Steps</th>
          <th class="num">Active %</th>
          <th class="num">DiT Time</th>
          <th class="num">Total Time</th>
          <th class="num">Speedup (DiT)</th>
          <th class="num">Unedited PSNR</th>
        </tr>
      </thead>
      <tbody id="logBody">
        <tr><td colspan="9" style="color:#627597;text-align:center;padding:14px;">Run your first edit or Ideogram comparison above to populate live M2 timings.</td></tr>
      </tbody>
    </table>
  </div>
</div>

<canvas id="capCanvas" width="512" height="512" style="display:none;"></canvas>

<script>
let SAMPLES = [];
let activeSample = null;
let customBlob = null;
let customTitle = null;
let busy = false;
let camStream = null;
let firstRow = true;
let pollTimer = null;

const sampleGrid = document.getElementById('sampleGrid');
const chipBox = document.getElementById('chipBox');
const promptIn = document.getElementById('promptIn');
const srcImg = document.getElementById('srcImg');
const vid = document.getElementById('vid');
const srcLbl = document.getElementById('srcLbl');
const mapImg = document.getElementById('mapImg');
const mapHint = document.getElementById('mapHint');
const mapLbl = document.getElementById('mapLbl');
const spImg = document.getElementById('spImg');
const spHint = document.getElementById('spHint');
const spLbl = document.getElementById('spLbl');
const dnCard = document.getElementById('denseCard');
const dnImg = document.getElementById('dnImg');
const dnLbl = document.getElementById('dnLbl');
const igCard = document.getElementById('ideoCard');
const igImg = document.getElementById('igImg');
const igLbl = document.getElementById('igLbl');
const stageGrid = document.getElementById('stageGrid');
const spinSp = document.getElementById('spinSp');
const spinSpTxt = document.getElementById('spinSpTxt');
const spinDn = document.getElementById('spinDn');
const spinDnTxt = document.getElementById('spinDnTxt');
const spinIg = document.getElementById('spinIg');
const spinIgTxt = document.getElementById('spinIgTxt');
const btnSparse = document.getElementById('btnSparse');
const btnCompareDense = document.getElementById('btnCompareDense');
const btnCompareIdeo = document.getElementById('btnCompareIdeo');
const btnCompareAll = document.getElementById('btnCompareAll');
const btnUpload = document.getElementById('btnUpload');
const fileIn = document.getElementById('fileIn');
const btnCamSnap = document.getElementById('btnCamSnap');
const selSize = document.getElementById('selSize');
const selSteps = document.getElementById('selSteps');
const selIdeoSteps = document.getElementById('selIdeoSteps');
const rngAlpha = document.getElementById('rngAlpha');
const alphaVal = document.getElementById('alphaVal');
const seedIn = document.getElementById('seedIn');
const bTime = document.getElementById('bTime');
const bActive = document.getElementById('bActive');
const bPsnr = document.getElementById('bPsnr');
const bIdeo = document.getElementById('bIdeo');
const stepDetail = document.getElementById('stepDetail');
const logBody = document.getElementById('logBody');
const capCanvas = document.getElementById('capCanvas');
const capCtx = capCanvas.getContext('2d');

rngAlpha.oninput = () => { alphaVal.textContent = parseFloat(rngAlpha.value).toFixed(2); };

async function loadSamples() {
  const res = await fetch('/api/samples');
  SAMPLES = await res.json();
  sampleGrid.innerHTML = '';
  SAMPLES.forEach((s, idx) => {
    const d = document.createElement('div');
    d.className = 'sitem';
    d.dataset.id = s.id;
    d.innerHTML = `<img src="/api/sample_img/${s.id}" /><div class="slbl">${s.title}</div>`;
    d.onclick = () => selectSample(s);
    sampleGrid.appendChild(d);
    if (idx === 0) selectSample(s);
  });
}

function selectSample(s) {
  stopCamIfOpen();
  activeSample = s;
  customBlob = null;
  customTitle = null;
  document.querySelectorAll('.sitem').forEach(el => el.classList.toggle('active', el.dataset.id === s.id));
  srcImg.src = `/api/sample_img/${s.id}`;
  srcImg.style.display = 'block';
  srcLbl.textContent = s.title;
  promptIn.value = s.prompts[0];
  chipBox.innerHTML = '';
  s.prompts.forEach(p => {
    const c = document.createElement('span');
    c.className = 'chip';
    c.textContent = p;
    c.onclick = () => { promptIn.value = p; };
    chipBox.appendChild(c);
  });
}

function stopCamIfOpen() {
  if (camStream) {
    camStream.getTracks().forEach(t => t.stop());
    camStream = null;
    vid.style.display = 'none';
    btnCamSnap.textContent = 'Snap From Webcam';
  }
}

btnUpload.onclick = () => fileIn.click();
fileIn.onchange = () => {
  const f = fileIn.files[0];
  if (!f) return;
  stopCamIfOpen();
  customBlob = f;
  customTitle = f.name.slice(0, 18);
  activeSample = null;
  document.querySelectorAll('.sitem').forEach(el => el.classList.remove('active'));
  srcImg.src = URL.createObjectURL(f);
  srcImg.style.display = 'block';
  srcLbl.textContent = customTitle;
};

btnCamSnap.onclick = async () => {
  if (!camStream) {
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false });
      vid.srcObject = camStream;
      await vid.play();
      vid.style.display = 'block';
      srcImg.style.display = 'none';
      btnCamSnap.textContent = 'Capture Photo Now';
      srcLbl.textContent = 'Live Webcam (click Capture)';
    } catch (e) { alert('Camera error: ' + e.message); }
  } else {
    const vw = vid.videoWidth || 640, vh = vid.videoHeight || 480, side = Math.min(vw, vh);
    capCanvas.width = 512; capCanvas.height = 512;
    capCtx.save(); capCtx.translate(512, 0); capCtx.scale(-1, 1);
    capCtx.drawImage(vid, (vw - side)/2, (vh - side)/2, side, side, 0, 0, 512, 512);
    capCtx.restore();
    customBlob = await new Promise(r => capCanvas.toBlob(r, 'image/jpeg', 0.95));
    customTitle = 'Webcam Snap';
    activeSample = null;
    stopCamIfOpen();
    document.querySelectorAll('.sitem').forEach(el => el.classList.remove('active'));
    srcImg.src = URL.createObjectURL(customBlob);
    srcImg.style.display = 'block';
    srcLbl.textContent = customTitle;
  }
};

function addLogRow(imgName, prompt, mode, sz, steps, actPct, ditSec, totSec, speedupTxt, psnr) {
  if (firstRow) { logBody.innerHTML = ''; firstRow = false; }
  const tr = document.createElement('tr');
  let modeHtml = mode;
  if (mode.includes('SparseEdit')) modeHtml = `<span class="tag-ok">${mode}</span>`;
  else if (mode.includes('Ideogram')) modeHtml = `<span class="tag-purp">${mode}</span>`;
  else modeHtml = `<span class="tag-gold">${mode}</span>`;
  tr.innerHTML = `
    <td>${imgName}</td>
    <td>${prompt}</td>
    <td>${modeHtml}</td>
    <td>${sz}px / ${steps}s</td>
    <td class="num">${actPct.toFixed(1)}%</td>
    <td class="num"><b>${ditSec.toFixed(2)}s</b></td>
    <td class="num">${totSec.toFixed(2)}s</td>
    <td class="num">${speedupTxt || '—'}</td>
    <td class="num"><span class="tag-gold">${psnr > 0 ? psnr.toFixed(1) + ' dB' : '—'}</span></td>
  `;
  logBody.prepend(tr);
}

function startStatusPoll() {
  stopStatusPoll();
  pollTimer = setInterval(async () => {
    try {
      const r = await fetch('/api/status');
      const s = await r.json();
      if (s.status) {
        bTime.textContent = '⏳ ' + s.status;
        spinSpTxt.textContent = s.status;
        spinDnTxt.textContent = s.status;
        spinIgTxt.textContent = s.status;
      }
    } catch (_) {}
  }, 650);
}

function stopStatusPoll() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

async function runEdit(mode) {
  if (busy) return;
  const prompt = promptIn.value.trim();
  if (!prompt) return;
  const sz = parseInt(selSize.value, 10);
  const steps = parseInt(selSteps.value, 10);
  const ideoSteps = parseInt(selIdeoSteps.value, 10);
  const alpha = parseFloat(rngAlpha.value);
  const seed = parseInt(seedIn.value, 10) || 42;
  const imgName = activeSample ? activeSample.title : (customTitle || 'Custom');

  busy = true;
  [btnSparse, btnCompareDense, btnCompareIdeo, btnCompareAll].forEach(b => b.disabled = true);

  const showDense = (mode === 'compare_dense' || mode === 'compare_all');
  const showIdeo = (mode === 'compare_ideo' || mode === 'compare_all');
  dnCard.style.display = showDense ? 'block' : 'none';
  igCard.style.display = showIdeo ? 'block' : 'none';
  stageGrid.classList.remove('four', 'five');
  if (showDense && showIdeo) stageGrid.classList.add('five');
  else if (showDense || showIdeo) stageGrid.classList.add('four');

  spinSp.classList.add('show');
  if (showDense) spinDn.classList.add('show');
  if (showIdeo) spinIg.classList.add('show');
  startStatusPoll();

  try {
    let bodyBlob = customBlob;
    if (!bodyBlob && activeSample) {
      const r = await fetch(`/api/sample_img/${activeSample.id}`);
      bodyBlob = await r.blob();
    }
    const url = `/api/edit?prompt=${encodeURIComponent(prompt)}&size=${sz}&steps=${steps}&ideo_steps=${ideoSteps}&seed=${seed}&alpha=${alpha}&mode=${encodeURIComponent(mode)}`;
    const resp = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: bodyBlob });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || 'Edit failed');

    if (data.sparse) {
      const sp = data.sparse;
      mapImg.src = 'data:image/jpeg;base64,' + sp.map_b64;
      mapImg.style.display = 'block';
      mapHint.style.display = 'none';

      spImg.src = 'data:image/jpeg;base64,' + sp.out_b64;
      spImg.style.display = 'block';
      spHint.style.display = 'none';

      const cacheTxt = sp.prompt_cache_hit ? ' • Prompt Cache 0ms' : '';
      bTime.textContent = `⚡ SparseEdit: ${sp.total_sec.toFixed(2)}s total (DiT ${sp.dit_sec.toFixed(2)}s)${cacheTxt}`;
      bActive.textContent = `Active: ${sp.active_pct.toFixed(1)}% (${sp.token_cut.toFixed(1)}× cut)`;
      bPsnr.textContent = `Unedited Lock: ${sp.unedited_psnr_db.toFixed(1)} dB`;
      mapLbl.textContent = `${sp.active_pct.toFixed(1)}% active (${sp.token_cut.toFixed(1)}× cut)`;
      spLbl.textContent = `DiT ${sp.dit_sec.toFixed(2)}s • Total ${sp.total_sec.toFixed(2)}s • ${sp.unedited_psnr_db.toFixed(1)} dB`;
      stepDetail.textContent = sp.step_ms.length ? `Sparse steps: ${sp.step_ms.map(x => (x/1000).toFixed(2)+'s').join(' → ')}` : '';

      let spSpeedup = '—';
      if (data.dit_speedup_vs_ideo && data.dit_speedup_vs_dense) {
        spSpeedup = `<span class="tag-ok">${data.dit_speedup_vs_dense}× vs Dense · ${data.dit_speedup_vs_ideo}× vs Ideo</span>`;
      } else if (data.dit_speedup_vs_ideo) {
        spSpeedup = `<span class="tag-ok">${data.dit_speedup_vs_ideo}× faster vs Ideo</span>`;
      } else if (data.dit_speedup_vs_dense) {
        spSpeedup = `<span class="tag-ok">${data.dit_speedup_vs_dense}× faster vs Dense</span>`;
      }
      addLogRow(imgName, prompt, 'FLUX.2 SparseEdit-MPP', sz, steps, sp.active_pct, sp.dit_sec, sp.total_sec, spSpeedup, sp.unedited_psnr_db);
    }

    if (data.dense) {
      const dn = data.dense;
      dnImg.src = 'data:image/jpeg;base64,' + dn.out_b64;
      dnImg.style.display = 'block';
      dnLbl.textContent = `DiT ${dn.dit_sec.toFixed(2)}s • Total ${dn.total_sec.toFixed(2)}s • ${dn.unedited_psnr_db.toFixed(1)} dB`;
      addLogRow(imgName, prompt, 'Dense FLUX.2 (100%)', sz, steps, 100.0, dn.dit_sec, dn.total_sec, '1.00× (Dense)', dn.unedited_psnr_db);
    }

    if (data.ideogram) {
      const ig = data.ideogram;
      igImg.src = 'data:image/jpeg;base64,' + ig.out_b64;
      igImg.style.display = 'block';
      igLbl.textContent = `DiT ${ig.dit_sec.toFixed(2)}s • Total ${ig.total_sec.toFixed(2)}s • ${ig.unedited_psnr_db.toFixed(1)} dB`;
      if (data.dit_speedup_vs_ideo) {
        bIdeo.textContent = `SparseEdit is ${data.dit_speedup_vs_ideo}× faster DiT (${data.total_speedup_vs_ideo}× total) vs Ideo 4.6`;
      }
      addLogRow(imgName, prompt, ig.mode, sz, ig.steps, 100.0, ig.dit_sec, ig.total_sec, '1.00× (Ideo)', ig.unedited_psnr_db);
    }
  } catch (e) {
    bTime.textContent = 'Error: ' + e.message;
  } finally {
    stopStatusPoll();
    busy = false;
    [btnSparse, btnCompareDense, btnCompareIdeo, btnCompareAll].forEach(b => b.disabled = false);
    spinSp.classList.remove('show');
    spinDn.classList.remove('show');
    spinIg.classList.remove('show');
  }
}

btnSparse.onclick = () => runEdit('sparse');
btnCompareDense.onclick = () => runEdit('compare_dense');
btnCompareIdeo.onclick = () => runEdit('compare_ideo');
btnCompareAll.onclick = () => runEdit('compare_all');
promptIn.addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') runEdit('sparse'); });

loadSamples();
</script>
</body>
</html>
"""

ENGINE = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
        elif self.path == "/api/samples":
            self._send(200, "application/json", json.dumps(SAMPLES).encode("utf-8"))
        elif self.path == "/api/status":
            self._send(200, "application/json", json.dumps({
                "status": ENGINE.status_text if ENGINE else "Starting...",
                "backend": ENGINE.active_backend if ENGINE else "none",
            }).encode("utf-8"))
        elif self.path.startswith("/api/sample_img/"):
            fname = os.path.basename(self.path.split("/api/sample_img/", 1)[1].split("?", 1)[0])
            p = SAMPLES_DIR / fname
            if p.exists():
                self._send(200, "image/png", p.read_bytes())
            else:
                self._send(404, "text/plain", b"Not found")
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n > 0 else b""
        if self.path.startswith("/api/edit"):
            q = parse_qs(urlparse(self.path).query)
            prompt = (q.get("prompt", [""])[0] or "").strip()
            size = int(q.get("size", ["384"])[0])
            steps = int(q.get("steps", ["3"])[0])
            ideo_steps = int(q.get("ideo_steps", ["2"])[0])
            seed = int(q.get("seed", ["42"])[0])
            alpha = float(q.get("alpha", ["0.25"])[0])
            mode = (q.get("mode", ["sparse"])[0] or "sparse").strip()
            try:
                res = ENGINE.edit(
                    body, prompt, size=size, steps=steps, ideo_steps=ideo_steps,
                    seed=seed, alpha=alpha, mode=mode
                )
                self._send(200, "application/json", json.dumps(res).encode("utf-8"))
            except Exception as e:
                self._send(500, "application/json", json.dumps({"ok": False, "error": str(e)}).encode("utf-8"))
        else:
            self._send(404, "text/plain", b"Not found")


def main():
    global ENGINE
    ENGINE = MultiBackendStudio()
    port = int(os.environ.get("PORT", "7860"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"\nFLUX.2 SPARSEEDIT-MPP vs IDEOGRAM 4.6 STUDIO READY -> http://localhost:{port}\n", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
