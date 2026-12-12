"""Quackles Cycles sweep: fewer samples + learned denoiser (OIDN) vs reference, crop similarity on dense crops.

Local CPU/Blender, $0. Refuses to start while any GPU job (mlx/mflux/comfy/ollama) is running.
Run: uv run --with numpy,pillow,scikit-image python -m evolution_lab.c4_cycles_sweep --quackles DIR --out DIR
Arms: baseline = production config (48 spp + OIDN). Candidates: N spp with/without OIDN.
Reference: 1024 spp, no denoiser, seed 100 (independent of candidate seeds).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from evolution_lab.c4_common import ReceiptV2, abba_blocks, check_gates, host_env, write_jsonl

DRIVER = Path(__file__).with_name("c4_cycles_driver.py")
GPU_PROC = re.compile(r"mflux|mlx_|mlx-|comfyui|ollama|draw ?things", re.I)
CROP = 160
N_CROPS = 3
GATES = [{"name": "crop", "metric": "crop_similarity", "floor": 0.95},
         {"name": "latency", "metric": "seconds_per_frame", "ceiling": 30.0}]
ARMS = {"base-48-oidn": (48, "oidn")}
for s in (4, 8, 16, 32):
    ARMS[f"s{s}-oidn"] = (s, "oidn")
    ARMS[f"s{s}-none"] = (s, "none")


def gpu_busy() -> list[str]:
    ps = subprocess.run(["ps", "-axo", "pid,command"], capture_output=True, text=True).stdout
    return [l.strip()[:120] for l in ps.splitlines() if GPU_PROC.search(l) and "c4_cycles_sweep" not in l]


def render(quackles: str, out_png: Path, samples: int, den: str, seed: int) -> dict:
    cmd = ["blender", "--background", "--threads", "8", "--python", str(DRIVER), "--", quackles, str(out_png), str(samples), den, str(seed)]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    m = re.search(r"C4_RENDER_SECONDS ([0-9.]+)", r.stdout)
    if r.returncode != 0 or not m or not out_png.exists():
        return {"ok": False, "err": (r.stderr or r.stdout)[-400:]}
    return {"ok": True, "render_s": float(m.group(1)), "wall_s": round(time.time() - t, 1)}


def load_gray(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L"), dtype=np.float64) / 255.0


def dense_crops(ref: np.ndarray) -> list[tuple[int, int]]:
    """Top-N non-overlapping CROPxCROP windows by local variance of the reference: the 'dense' regions."""
    h, w = ref.shape
    scores = []
    for y in range(0, h - CROP, 32):
        for x in range(0, w - CROP, 32):
            scores.append((float(ref[y:y + CROP, x:x + CROP].var()), y, x))
    scores.sort(reverse=True)
    picked: list[tuple[int, int]] = []
    for _, y, x in scores:
        if all(abs(y - py) >= CROP or abs(x - px) >= CROP for py, px in picked):
            picked.append((y, x))
        if len(picked) == N_CROPS:
            break
    return picked


def crop_similarity(img: np.ndarray, ref: np.ndarray, crops) -> list[float]:
    return [float(structural_similarity(img[y:y + CROP, x:x + CROP], ref[y:y + CROP, x:x + CROP], data_range=1.0))
            for y, x in crops]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quackles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--ref-samples", type=int, default=1024)
    a = ap.parse_args(argv)
    busy = gpu_busy()
    if busy:
        sys.exit(f"refusing: GPU job running {busy}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_png = out / "ref.png"
    if not ref_png.exists():
        r = render(a.quackles, ref_png, a.ref_samples, "none", 100)
        assert r["ok"], r
    ref = load_gray(ref_png)
    crops = dense_crops(ref)
    rows: list[ReceiptV2] = []
    # one ABBA/BAAB schedule per (baseline, candidate) pair; seeds cycle across slots
    cands = [x for x in a.arms if x != "base-48-oidn"]
    blk = 0
    for cand in cands:
        for order in abba_blocks("base-48-oidn", cand, 2):
            for slot, arm in enumerate(order):
                seed = a.seeds[(blk * 4 + slot) % len(a.seeds)]
                spp, den = ARMS[arm]
                png = out / f"{arm}.b{blk}.s{slot}.seed{seed}.png"
                r = render(a.quackles, png, spp, den, seed)
                env = host_env({"cpu_threads": "auto", "blender": "5.3.0", "samples": spp, "denoiser": den,
                                "crops": crops, "crop_px": CROP, "ref_samples": a.ref_samples, "pair": f"base-48-oidn|{cand}"})
                if not r["ok"]:
                    rows.append(ReceiptV2("c4-cycles", arm, "quackles-white", seed, blk, slot, "failed", env=env, note=r["err"]))
                else:
                    sims = crop_similarity(load_gray(png), ref, crops)
                    m = {"crop_similarity": min(sims), "crop_similarity_mean": float(np.mean(sims)),
                         "seconds_per_frame": r["render_s"]}
                    rows.append(ReceiptV2("c4-cycles", arm, "quackles-white", seed, blk, slot, "ok", metrics=m,
                                          gates=check_gates(m, GATES), latency_s=r["render_s"], env=env))
                print(rows[-1].to_json(), flush=True)
            blk += 1
    write_jsonl(str(out / "cycles_receipts.jsonl"), rows)
    print("wrote", out / "cycles_receipts.jsonl", len(rows))


if __name__ == "__main__":
    main()
