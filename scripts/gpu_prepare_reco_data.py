"""Prepare HiDream-ai/ReCo-Data paired video-editing dataset + pre-encoded Gemma-2-2B prompt cache on A100 NVMe.

Downloads clean standalone 2.3 GB ReCo-Data shards across all 4 tasks (add, replace, remove, style),
extracts 8-frame 384x384 paired JPEG sequences, strictly holds out examples.tar (204 clips) as
ZERO-LEAKAGE validation set, and pre-encodes all prompts ONCE with Sana's Gemma-2-2B encoder (BF16).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image


def extract_8_frames(mp4_path: Path, out_prefix: Path, size: int = 384, num_frames: int = 8) -> bool:
    try:
        import cv2
        cap = cv2.VideoCapture(str(mp4_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 4:
            cap.release()
            return False
        idxs = np.linspace(0, total - 1, num_frames).round().astype(int)
        idx_set = set(idxs.tolist())
        grabbed = {}
        fi = 0
        while cap.isOpened() and len(grabbed) < len(idx_set):
            ret, bgr = cap.read()
            if not ret:
                break
            if fi in idx_set:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                im = Image.fromarray(rgb).resize((size, size), Image.LANCZOS)
                grabbed[fi] = im
            fi += 1
        cap.release()
        if len(grabbed) < len(idx_set):
            return False
        for k, i in enumerate(idxs):
            grabbed[int(i)].save(f"{out_prefix}_{k}.jpg", quality=92)
        return True
    except Exception:
        return False


def extract_sbs_val_clip(args_tuple) -> dict | None:
    mp4_path, cat, out_dir, size, num_frames = args_tuple
    txt_p = mp4_path.with_suffix(".txt")
    prompt = txt_p.read_text().strip() if txt_p.exists() else ""
    if not prompt:
        return None
    cid = f"val_{cat}_{mp4_path.stem[:16]}"
    cdir = out_dir / cid
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        cap = cv2.VideoCapture(str(mp4_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 4:
            cap.release()
            return None
        idxs = np.linspace(0, total - 1, num_frames).round().astype(int)
        idx_set = set(idxs.tolist())
        grabbed = {}
        fi = 0
        while cap.isOpened() and len(grabbed) < len(idx_set):
            ret, bgr = cap.read()
            if not ret:
                break
            if fi in idx_set:
                grabbed[fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            fi += 1
        cap.release()
        if len(grabbed) < len(idx_set):
            return None
        for k, i in enumerate(idxs):
            rgb = grabbed[int(i)]
            mid = rgb.shape[1] // 2
            Image.fromarray(rgb[:, :mid]).resize((size, size), Image.LANCZOS).save(cdir / f"s_{k}.jpg", quality=93)
            Image.fromarray(rgb[:, mid:]).resize((size, size), Image.LANCZOS).save(cdir / f"e_{k}.jpg", quality=93)
        return {"id": cid, "hash": mp4_path.stem, "cat": cat, "prompt": prompt, "dir": str(cdir)}
    except Exception:
        return None


def process_pair_worker(args_tuple) -> dict | None:
    h, cat, prompt, src_mp4, tar_mp4, out_dir, size, num_frames = args_tuple
    cid = f"{cat}_{h[:16]}"
    cdir = out_dir / cid
    if (cdir / f"e_{num_frames-1}.jpg").exists():
        return {"id": cid, "hash": h, "cat": cat, "prompt": prompt, "dir": str(cdir)}
    cdir.mkdir(parents=True, exist_ok=True)
    ok_s = extract_8_frames(src_mp4, cdir / "s", size=size, num_frames=num_frames)
    if not ok_s:
        shutil.rmtree(cdir, ignore_errors=True)
        return None
    ok_e = extract_8_frames(tar_mp4, cdir / "e", size=size, num_frames=num_frames)
    if not ok_e:
        shutil.rmtree(cdir, ignore_errors=True)
        return None
    return {"id": cid, "hash": h, "cat": cat, "prompt": prompt, "dir": str(cdir)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="/mnt/nvme/reco_data")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--num_frames", type=int, default=8)
    ap.add_argument("--max_seq_len", type=int, default=96)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--shards", type=str, default="add:3,replace:3,remove:2,style:1")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.data_root)
    train_dir = root / "train_frames"
    val_dir = root / "val_frames"
    raw_dir = root / "raw_tmp"
    for d in (train_dir, val_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    repo = "HiDream-ai/ReCo-Data"

    # 1. Extract ZERO-LEAKAGE validation set from examples.tar (204 clips)
    print("[1/3] Preparing ZERO-LEAKAGE validation set from ReCo-Data/examples.tar...", flush=True)
    ex_tar = Path(hf_hub_download(repo_id=repo, filename="examples.tar", repo_type="dataset", local_dir=str(raw_dir)))
    ex_extract = raw_dir / "examples_unpacked"
    if not ex_extract.exists():
        with tarfile.open(ex_tar, "r") as tf:
            tf.extractall(ex_extract)
    ex_base = ex_extract / "examples"
    val_jobs = []
    for cat in ("add", "replace", "remove", "style"):
        cpath = ex_base / cat
        if not cpath.exists():
            continue
        for mp4 in sorted(cpath.glob("*.mp4")):
            val_jobs.append((mp4, cat, val_dir, args.size, args.num_frames))
    val_items = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(extract_sbs_val_clip, val_jobs):
            if res is not None:
                val_items.append(res)
    val_hashes = {x["hash"] for x in val_items}
    print(f"      Validation set ready: {len(val_items)} clips (strictly excluded from train)", flush=True)
    shutil.rmtree(ex_extract, ignore_errors=True)
    ex_tar.unlink(missing_ok=True)

    # 2. Download & extract training shards category by category (delete raw tars immediately to save NVMe!)
    print("[2/3] Downloading & extracting ReCo-Data training shards...", flush=True)
    shard_spec = {}
    for tok in args.shards.split(","):
        k, v = tok.split(":")
        shard_spec[k.strip()] = int(v.strip())

    train_items: List[dict] = []
    for cat, n_shards in shard_spec.items():
        if n_shards <= 0:
            continue
        cfg_file = f"{cat}/{cat}_data_configs.json"
        print(f"  [{cat}] Fetching {cfg_file}...", flush=True)
        cfg_p = Path(hf_hub_download(repo_id=repo, filename=cfg_file, repo_type="dataset", local_dir=str(raw_dir)))
        entries = json.loads(cfg_p.read_text())
        prompt_map: Dict[str, str] = {}
        for row in entries:
            sv = row.get("src_video", "")
            h = Path(sv).stem
            p = (row.get("instruction_final_refine") or row.get("instruction") or "").strip()
            if h and p:
                prompt_map[h] = p
        print(f"  [{cat}] Loaded {len(prompt_map):,} prompts; downloading {n_shards} shard pairs...", flush=True)

        for si in range(n_shards):
            src_fn = f"{cat}/src_videos/{cat}_src_video_{si:02d}.tar"
            tar_fn = f"{cat}/tar_videos/{cat}_tar_video_{si:02d}.tar"
            t_s = time.time()
            src_tar_p = Path(hf_hub_download(repo_id=repo, filename=src_fn, repo_type="dataset", local_dir=str(raw_dir)))
            tar_tar_p = Path(hf_hub_download(repo_id=repo, filename=tar_fn, repo_type="dataset", local_dir=str(raw_dir)))

            work_s = raw_dir / f"u_{cat}_{si}_src"
            work_t = raw_dir / f"u_{cat}_{si}_tar"
            work_s.mkdir(exist_ok=True)
            work_t.mkdir(exist_ok=True)
            with tarfile.open(src_tar_p, "r") as tf:
                tf.extractall(work_s)
            with tarfile.open(tar_tar_p, "r") as tf:
                tf.extractall(work_t)

            src_map = {p.stem: p for p in work_s.rglob("*.mp4")}
            tar_map = {p.stem: p for p in work_t.rglob("*.mp4")}
            common = sorted(set(src_map.keys()) & set(tar_map.keys()))

            jobs = []
            for h in common:
                if h in val_hashes:
                    continue
                pr = prompt_map.get(h, "")
                if not pr:
                    continue
                jobs.append((h, cat, pr, src_map[h], tar_map[h], train_dir, args.size, args.num_frames))

            added = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(process_pair_worker, jobs):
                    if res is not None:
                        train_items.append(res)
                        added += 1

            print(f"    [{cat} shard {si:02d}] matched={len(jobs)} -> extracted={added} clips in {time.time()-t_s:.1f}s (total train={len(train_items):,})", flush=True)
            shutil.rmtree(work_s, ignore_errors=True)
            shutil.rmtree(work_t, ignore_errors=True)
            src_tar_p.unlink(missing_ok=True)
            tar_tar_p.unlink(missing_ok=True)
        cfg_p.unlink(missing_ok=True)

    # Clear HF hub cache of raw dataset tars
    shutil.rmtree(raw_dir, ignore_errors=True)

    # 3. Pre-encode ALL unique prompts ONCE with Gemma-2-2B (exact Sana_600M_512px pipeline!)
    print(f"\n[3/3] Pre-encoding prompts with Gemma-2-2B (max_seq_len={args.max_seq_len}, BF16)...", flush=True)
    custom_test_prompts = [
        "",
        "put stylish black sunglasses on him",
        "change his hair to bright vibrant red hair",
        "change his sweater to a bright blue denim jacket",
        "change the black vintage car to glossy Ferrari red",
        "change the black swan into a pure white swan",
        "Convert the video into a cyberpunk neon anime style",
    ]
    all_prompts = sorted(set(custom_test_prompts + [x["prompt"] for x in val_items] + [x["prompt"] for x in train_items]))
    p2idx = {p: i for i, p in enumerate(all_prompts)}
    for x in train_items:
        x["p_idx"] = p2idx[x["prompt"]]
    for x in val_items:
        x["p_idx"] = p2idx[x["prompt"]]

    from diffusers import SanaPipeline
    pipe = SanaPipeline.from_pretrained(
        "Efficient-Large-Model/Sana_600M_512px_diffusers",
        transformer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    N = len(all_prompts)
    embs = torch.empty((N, args.max_seq_len, 2304), dtype=torch.bfloat16)
    masks = torch.empty((N, args.max_seq_len), dtype=torch.bool)
    bs_enc = 64
    t_enc = time.time()
    with torch.no_grad():
        for i in range(0, N, bs_enc):
            batch_p = all_prompts[i : i + bs_enc]
            pe, pm, _, _ = pipe.encode_prompt(
                prompt=batch_p,
                do_classifier_free_guidance=False,
                device="cuda",
                max_sequence_length=args.max_seq_len,
            )
            embs[i : i + len(batch_p)] = pe.to(torch.bfloat16).cpu()
            masks[i : i + len(batch_p)] = pm.bool().cpu()
            if (i // bs_enc) % 40 == 0 or i + bs_enc >= N:
                print(f"    encoded {min(i+bs_enc, N):,}/{N:,} prompts ({time.time()-t_enc:.1f}s)", flush=True)

    del pipe
    torch.cuda.empty_cache()

    torch.save({"prompts": all_prompts, "embs": embs, "masks": masks, "p2idx": p2idx}, root / "prompt_cache_bf16.pt")
    (root / "manifest.json").write_text(json.dumps({"train": train_items, "val": val_items, "max_seq_len": args.max_seq_len}))
    print(f"\n[DATA READY] train={len(train_items):,} clips | val={len(val_items)} clips | unique_prompts={N:,} | total time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
