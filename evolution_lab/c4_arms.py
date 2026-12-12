"""VM-side arm runner. One arm per process / venv (they pin different torch stacks).

python c4_arms.py ARM --inputs DIR --out DIR --items a b --seeds 1 2 [--order-file order.json]
Inputs: DIR/<item>.png RGBA cutouts from BiRefNet (c4_birefnet.py). Writes OUT/<arm>/<item>_s<seed>.glb and
OUT/<arm>/results.jsonl with latency_s (model load + one warmup excluded) and peak_vram_mb (torch max_memory_allocated).
Lazy imports: each arm only imports its own stack.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from PIL import Image


def white_rgb(rgba_path: str) -> Image.Image:
    im = Image.open(rgba_path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB")


# ---- arms: each returns (run(image_path, seed, out_glb), cleanup) ------------------------------------------------

def arm_trellis2(args):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, args.trellis_dir)
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel
    # Deviation (recorded in receipts): no HF token here, so gated facebook/dinov3-* and briaai/RMBG-2.0 are unreachable.
    # Swap in an ungated community re-upload of the same DINOv3 weights and ZhengPeng7/BiRefNet (RMBG-2.0's base arch;
    # inputs are already BiRefNet cutouts so rembg is skipped anyway).
    from huggingface_hub import snapshot_download
    d = snapshot_download("microsoft/TRELLIS.2-4B", local_dir=os.path.expanduser("~/trellis2_weights"))
    cfg = json.load(open(f"{d}/pipeline.json"))
    cfg["args"]["image_cond_model"]["args"]["model_name"] = os.environ.get("C4_DINOV3", "camenduru/dinov3-vitl16-pretrain-lvd1689m")
    cfg["args"]["rembg_model"]["args"]["model_name"] = "ZhengPeng7/BiRefNet"
    json.dump(cfg, open(f"{d}/pipeline.json", "w"))
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(d)
    pipe.cuda()

    def run(img_path, seed, out_glb):
        mesh = pipe.run(Image.open(img_path), seed=seed)[0]
        mesh.simplify(16777216)
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
            attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=200000, texture_size=2048, remesh=True, remesh_band=1, remesh_project=0, verbose=False)
        glb.export(out_glb)
    return run


def arm_step1x(args):
    sys.path.insert(0, args.step1x_dir)
    import trimesh
    from step1x3d_geometry.models.pipelines.pipeline import Step1X3DGeometryPipeline
    from step1x3d_geometry.models.pipelines.pipeline_utils import reduce_face, remove_degenerate_face
    geo = Step1X3DGeometryPipeline.from_pretrained("stepfun-ai/Step1X-3D", subfolder="Step1X-3D-Geometry-1300m").to("cuda")
    tex = None
    if not args.no_texture:
        from step1x3d_texture.pipelines.step1x_3d_texture_synthesis_pipeline import Step1X3DTexturePipeline
        tex = Step1X3DTexturePipeline.from_pretrained("stepfun-ai/Step1X-3D", subfolder="Step1X-3D-Texture")

    def run(img_path, seed, out_glb):
        g = torch.Generator(device=geo.device)
        g.manual_seed(seed)
        out = geo(img_path, guidance_scale=7.5, num_inference_steps=50, generator=g)
        mesh = out.mesh[0]
        if tex is not None:
            mesh = reduce_face(remove_degenerate_face(mesh))
            mesh = tex(img_path, mesh, seed=seed)
        mesh.export(out_glb)
    return run


def arm_partcrafter(args):
    sys.path.insert(0, args.partcrafter_dir)
    import trimesh
    from huggingface_hub import snapshot_download
    from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
    w = snapshot_download("wgsxm/PartCrafter", local_dir=f"{args.partcrafter_dir}/pretrained_weights/PartCrafter")
    pipe = PartCrafterPipeline.from_pretrained(w).to("cuda", torch.float16)

    def run(img_path, seed, out_glb):
        img = white_rgb(img_path)
        n = args.num_parts
        meshes = pipe(image=[img] * n, attention_kwargs={"num_parts": n}, num_tokens=1024,
                      generator=torch.Generator(device=pipe.device).manual_seed(seed), num_inference_steps=50,
                      guidance_scale=7.0, max_num_expanded_coords=int(1e9), use_flash_decoder=False).meshes
        parts = [m for m in meshes if m is not None and len(m.faces) > 1]
        if not parts:
            raise RuntimeError("all parts failed to decode")
        trimesh.Scene(parts).export(out_glb)
    return run


ARMS = {"trellis2": arm_trellis2, "step1x3d": arm_step1x, "partcrafter": arm_partcrafter}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--schedule", help="json list of [item, seed, block, slot]; overrides items x seeds")
    ap.add_argument("--trellis-dir", default=os.path.expanduser("~/TRELLIS.2"))
    ap.add_argument("--step1x-dir", default=os.path.expanduser("~/Step1X-3D"))
    ap.add_argument("--partcrafter-dir", default=os.path.expanduser("~/PartCrafter"))
    ap.add_argument("--num-parts", type=int, default=3)
    ap.add_argument("--no-texture", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    run = ARMS[a.arm](a)
    load_s = time.time() - t_load
    jobs = json.load(open(a.schedule)) if a.schedule else [[i, s, 0, 0] for i in a.items for s in a.seeds]
    first = Path(a.inputs) / f"{jobs[0][0]}.png"
    run(str(first), 0, str(out / "_warmup.glb"))  # excluded from latency: CUDA init, kernel autotune
    with open(out / "results.jsonl", "a") as f:
        for item, seed, block, slot in jobs:
            img, glb = str(Path(a.inputs) / f"{item}.png"), out / f"{item}_s{seed}.glb"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            row = {"arm": a.arm, "item": item, "seed": seed, "block": block, "slot": slot, "load_s": round(load_s, 1)}
            try:
                run(img, seed, str(glb))
                torch.cuda.synchronize()
                row |= {"status": "ok", "latency_s": round(time.time() - t0, 2), "glb": str(glb),
                        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
            except Exception as e:  # record, keep going: a failed generation is a measurement
                row |= {"status": "failed", "err": f"{type(e).__name__}: {e}"[:400], "tb": traceback.format_exc()[-800:],
                        "latency_s": round(time.time() - t0, 2)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row)[:300], flush=True)


if __name__ == "__main__":
    main()
