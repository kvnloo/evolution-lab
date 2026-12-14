"""C2 VM step 2: per-arm generation with ABBA/BAAB ordering. Runs on the L4 box; resumable via cells.jsonl.

  python c2_runner.py embed  KIND            # precompute prompt embeds (text encoder never resident during timing)
  python c2_runner.py gen    KIND            # ABBA/BAAB timed generation -> out/<kind>/<arm>/<id>.{png|npy,mp4}, cells.jsonl
  python c2_runner.py probe  KIND ARM        # isolated-process peak VRAM for one arm
  python c2_runner.py calib  KIND            # MagCache ratio calibration on held-out prompt, frozen to calib_<kind>.json
KIND in {image, video}. Layout under $C2_ROOT (default ~/w): <key>/ weights, emb_<kind>.pt, calib_<kind>.json, out/, cells.jsonl
Latency = cuda-synced wall seconds of denoise + VAE decode with prompt embeds precomputed.
"""
from __future__ import annotations

import contextlib
import gc
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(os.environ.get("C2_ROOT", os.path.expanduser("~/w")))
OUT = ROOT / "out"
CELLS = ROOT / "cells.jsonl"
PROMPTS = Path(os.environ.get("C2_PROMPTS", os.path.expanduser("~/prompts.jsonl")))
INT4_FILE = "svdq-int4_r32-z-image-turbo.safetensors"
CALIB_PROMPT = {"id": 99, "prompt": "A calico cat sitting on a sunny windowsill, photograph", "seed": 99}
CALIB_PROMPT_V = {"id": 99, "prompt": "A paper boat drifting down a rain-filled gutter, close-up", "seed": 99, "frames": 25}

CONFIG = {
    "image": {"res": (1024, 1024), "steps": 8, "guidance": 0.0,
              "mag": {"threshold": 0.06, "max_skip_steps": 3, "retention_ratio": 0.2}},
    "video": {"res": (480, 832), "frames": 25, "steps": 20, "guidance": 5.0,
              "neg": "blurry, low quality, distorted, static, worst quality",
              "mag": {"threshold": 0.06, "max_skip_steps": 3, "retention_ratio": 0.2}},
}
ARMS = {"image": ["base", "int4", "sage", "magcache", "int4+sage", "int4+magcache"],
        "video": ["base", "sage", "magcache", "sage+magcache"]}
DTYPE = torch.bfloat16


def prompts(kind: str):
    rows = [json.loads(x) for x in PROMPTS.read_text().splitlines() if x.strip()]
    return [r for r in rows if r["kind"] == kind]


def sync():
    torch.cuda.synchronize()


def free():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- builders
def make_cacheable(t):
    """diffusers' ZImageTransformer2DModel lacks CacheMixin (no enable_cache) though MagCache has block metadata for it.
    Graft CacheMixin on the class and wrap forward in cache_context (the Z-Image pipeline never opens one)."""
    from diffusers.models.cache_utils import CacheMixin
    cls = type(t)
    if not isinstance(t, CacheMixin):
        cls.__bases__ = cls.__bases__ + (CacheMixin,)
        t._cache_config = None
    if not getattr(t, "_ctx_wrapped", False):
        orig = t.forward

        def fwd(*a, **k):
            with t.cache_context("cond"):
                return orig(*a, **k)
        t.forward = fwd
        t._ctx_wrapped = True

        # MagCache's default walker would chain noise_refiner -> context_refiner -> layers as one residual stream
        # (context_refiner runs on text tokens); hook only the 30 main `layers`, and name the block's `x` arg.
        def enable_cache(config):
            from diffusers.hooks import apply_mag_cache  # noqa
            from diffusers.hooks._helpers import TransformerBlockRegistry
            TransformerBlockRegistry.get(type(t.layers[0])).hidden_states_argument_name = "x"
            shim = torch.nn.Module()
            shim.transformer_blocks = t.layers
            apply_mag_cache(shim, config)
            t._cache_config = config

        def disable_cache():
            from diffusers.hooks import HookRegistry
            from diffusers.hooks.mag_cache import _MAG_CACHE_BLOCK_HOOK, _MAG_CACHE_LEADER_BLOCK_HOOK
            for b in t.layers:
                r = HookRegistry.check_if_exists_or_initialize(b)
                for name in (_MAG_CACHE_LEADER_BLOCK_HOOK, _MAG_CACHE_BLOCK_HOOK):
                    if r.get_hook(name) is not None:
                        r.remove_hook(name)
            t._cache_config = None
        t.enable_cache, t.disable_cache = enable_cache, disable_cache
    return t



def build_image(variants=("bf16", "int4"), with_te=False):
    from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
    kw = {"transformer": None} if with_te else {"text_encoder": None, "tokenizer": None}  # embed pass: no denoiser resident (24 GB L4)
    pipe = ZImagePipeline.from_pretrained(str(ROOT / "image_base"), torch_dtype=DTYPE, **kw)
    ts = {}
    if "bf16" in variants:
        ts["bf16"] = pipe.transformer
    else:
        pipe.transformer = None
    if "int4" in variants:
        from nunchaku import NunchakuZImageTransformer2DModel
        ts["int4"] = NunchakuZImageTransformer2DModel.from_pretrained(str(ROOT / "image_int4" / INT4_FILE), torch_dtype=DTYPE)
    pipe.to("cuda")
    for t in ts.values():
        t.to("cuda") if hasattr(t, "to") else None
        if t is not None and not hasattr(t, "cache_context"):
            make_cacheable(t)
    return pipe, ts


def build_video(with_te=False):
    from diffusers import AutoencoderKLWan, WanPipeline
    p = str(ROOT / "video_base")
    vae = AutoencoderKLWan.from_pretrained(p, subfolder="vae", torch_dtype=torch.float32)
    kw = {"transformer": None} if with_te else {"text_encoder": None, "tokenizer": None}
    pipe = WanPipeline.from_pretrained(p, vae=vae, torch_dtype=DTYPE, **kw)
    pipe.vae.enable_tiling()  # fp32 VAE decode of 25x480x832 OOMs on 22 GiB L4 untiled (measured); same for every arm
    pipe.to("cuda")
    return pipe, {"bf16": pipe.transformer}


# ---------------------------------------------------------------- arm control
def set_arm(kind, pipe, ts, arm, ratios=None):
    """Select transformer variant, attention backend and cache hook for `arm`. Raises on unsupported combos."""
    cfg = CONFIG[kind]
    t = ts["int4" if "int4" in arm else "bf16"]
    for x in ts.values():
        if hasattr(x, "disable_cache"):
            with contextlib.suppress(Exception):
                x.disable_cache()
        if hasattr(x, "set_attention_backend") and "int4" not in str(type(x)).lower():
            x.set_attention_backend("native")
    pipe.transformer = t
    if "sage" in arm:
        t.set_attention_backend("sage")
    if "magcache" in arm:
        from diffusers import MagCacheConfig
        t.enable_cache(MagCacheConfig(num_inference_steps=cfg["steps"], mag_ratios=ratios, **cfg["mag"]))


def call_kwargs(kind, row, emb):
    cfg = CONFIG[kind]
    h, w = cfg["res"]
    g = torch.Generator("cuda").manual_seed(row["seed"])
    base = dict(height=h, width=w, num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"], generator=g)
    if kind == "image":
        base.update(prompt_embeds=emb["pe"], output_type="pil")
        if cfg["guidance"] > 1:
            base.update(negative_prompt_embeds=emb["ne"])
    else:
        base.update(prompt_embeds=emb["pe"], negative_prompt_embeds=emb["ne"], num_frames=cfg["frames"], output_type="np")
    return base


def run_once(kind, pipe, row, emb):
    sync()
    t0 = time.perf_counter()
    out = pipe(**call_kwargs(kind, row, emb))
    sync()
    return out, time.perf_counter() - t0


def to_dev(x):
    return [i.to("cuda") for i in x] if isinstance(x, list) else x.to("cuda")


def load_emb(kind):
    d = torch.load(ROOT / f"emb_{kind}.pt")
    return {k: {kk: to_dev(vv) for kk, vv in v.items()} for k, v in d.items()}


def out_file(kind, arm, row) -> Path:
    return OUT / kind / arm.replace("+", "_") / f"{row['id']}.{'png' if kind == 'image' else 'npy'}"


def save_output(kind, arm, row, out):
    f = out_file(kind, arm, row)
    f.parent.mkdir(parents=True, exist_ok=True)
    if kind == "image":
        out.images[0].save(f)
    else:
        import numpy as np
        from diffusers.utils import export_to_video
        fr = out.frames[0]
        np.save(f, (fr * 255).round().astype("uint8"))
        export_to_video(list(fr), str(f.with_suffix(".mp4")), fps=16)


# ---------------------------------------------------------------- subcommands
@torch.no_grad()
def cmd_embed(kind):
    rows = prompts(kind) + [CALIB_PROMPT if kind == "image" else CALIB_PROMPT_V]
    if kind == "image":
        pipe, _ = build_image(variants=("bf16",), with_te=True)
        emb = {}
        for r in rows:
            pe, ne = pipe.encode_prompt(r["prompt"], device="cuda", do_classifier_free_guidance=False)
            emb[str(r["id"])] = {"pe": [x.cpu() for x in pe]}
    else:
        pipe, _ = build_video(with_te=True)
        emb = {}
        for r in rows:
            pe, ne = pipe.encode_prompt(r["prompt"], CONFIG["video"]["neg"], do_classifier_free_guidance=True, device="cuda")
            emb[str(r["id"])] = {"pe": pe.cpu(), "ne": ne.cpu()}
    torch.save(emb, ROOT / f"emb_{kind}.pt")
    print("embedded", list(emb))


def cmd_calib(kind):
    from diffusers import MagCacheConfig
    pipe, ts = build_image(("bf16",)) if kind == "image" else build_video()
    emb = load_emb(kind)
    cfg = CONFIG[kind]
    row = CALIB_PROMPT if kind == "image" else CALIB_PROMPT_V
    t = ts["bf16"]
    t.enable_cache(MagCacheConfig(num_inference_steps=cfg["steps"], calibrate=True, **cfg["mag"]))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_once(kind, pipe, row, emb[str(row["id"])])
    txt = buf.getvalue()
    m = re.search(r"\[MagCache\] Calibration Complete.*?\n(\[[^\]]*\])", txt, re.S)
    assert m, txt[-500:]
    ratios = json.loads(m.group(1))
    (ROOT / f"calib_{kind}.json").write_text(json.dumps({"mag_ratios": ratios, "prompt": row, "cfg": cfg["mag"]}))
    print("calib", kind, len(ratios), ratios)


def done_keys():
    if not CELLS.exists():
        return set()
    return {(r["kind"], r["arm"], r["prompt_id"], r["block"]) for r in map(json.loads, CELLS.read_text().splitlines()) if r.get("status") == "ok"}


def append_cell(row):
    with open(CELLS, "a") as f:
        f.write(json.dumps(row) + "\n")


def cmd_gen(kind):
    cfg = CONFIG[kind]
    pipe, ts = build_image() if kind == "image" else build_video()
    emb = load_emb(kind)
    ratios = json.loads((ROOT / f"calib_{kind}.json").read_text())["mag_ratios"] if any("magcache" in a for a in ARMS[kind]) else None
    done = done_keys()
    rows = prompts(kind)
    unsupported = {}
    # warmup: one untimed gen per arm so compile/autotune/hook init never lands in a timed cell
    for arm in ARMS[kind]:
        try:
            set_arm(kind, pipe, ts, arm, ratios)
            run_once(kind, pipe, rows[0], emb[str(rows[0]["id"])])
        except Exception as e:  # unsupported combo: record, never silently drop
            unsupported[arm] = f"{type(e).__name__}: {str(e)[:300]}"
            append_cell({"kind": kind, "arm": arm, "status": "unsupported", "error": unsupported[arm]})
            print("UNSUPPORTED", arm, unsupported[arm], flush=True)
    live = [a for a in ARMS[kind] if a not in unsupported]
    assert "base" in live
    for row in rows:
        e = emb[str(row["id"])]
        for arm in [a for a in live if a != "base"]:
            seq = ["base", arm, arm, "base"] if row["id"] % 2 == 0 else [arm, "base", "base", arm]  # ABBA / BAAB
            block = f"{row['id']}:{arm}"
            if (kind, arm, row["id"], block) in done:
                continue
            res = []
            for pos, a in enumerate(seq):
                set_arm(kind, pipe, ts, a, ratios)
                torch.cuda.reset_peak_memory_stats()
                out, dt = run_once(kind, pipe, row, e)
                res.append({"kind": kind, "arm": a, "prompt_id": row["id"], "seed": row["seed"], "block": block, "pos": pos,
                            "order": "ABBA" if row["id"] % 2 == 0 else "BAAB", "latency_s": round(dt, 4),
                            "peak_alloc_gib_colocated": round(torch.cuda.max_memory_allocated() / 2**30, 3), "status": "ok"})
                if not out_file(kind, a, row).exists():
                    save_output(kind, a, row, out)
            for r in res:
                append_cell(r)
            print("block", block, [(r["arm"], r["latency_s"]) for r in res], flush=True)
    (ROOT / f"unsupported_{kind}.json").write_text(json.dumps(unsupported))


def cmd_probe(kind, arm):
    variants = ("int4",) if "int4" in arm else ("bf16",)
    pipe, ts = build_image(variants) if kind == "image" else build_video()
    emb = load_emb(kind)
    ratios = json.loads((ROOT / f"calib_{kind}.json").read_text())["mag_ratios"] if "magcache" in arm else None
    row = prompts(kind)[0]
    set_arm(kind, pipe, ts, arm, ratios)
    run_once(kind, pipe, row, emb[str(row["id"])])
    free()
    torch.cuda.reset_peak_memory_stats()
    _, dt = run_once(kind, pipe, row, emb[str(row["id"])])
    rec = {"kind": kind, "arm": arm, "status": "ok", "probe": "isolated_process", "latency_s": round(dt, 4),
           "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
    with open(ROOT / "vram_probe.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"embed": cmd_embed, "gen": cmd_gen, "probe": cmd_probe, "calib": cmd_calib}[c](*a)
