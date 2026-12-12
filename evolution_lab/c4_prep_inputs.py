"""Render the single-view input image for each GT glb (local Blender, serialized by the caller).

uv run --with numpy,scipy,trimesh,pillow python -m evolution_lab.c4_prep_inputs GT_DIR OUT_DIR [AZ=30]
Writes OUT/<item>_input.png (1024px, white bg) and OUT/<item>_gtnorm.glb. Input view is az=AZ, elev 15 (same rig as scoring).
"""
import os
import subprocess
import sys
from pathlib import Path

from evolution_lab.c4_3d_score import RENDER, load_scene, normalise

gt_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
az = sys.argv[3] if len(sys.argv) > 3 else "30"
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, STUDIO_LOCAL_OK="1")
for glb in sorted(gt_dir.glob("*.glb")):
    item = glb.stem
    norm = out / f"{item}_gtnorm.glb"
    normalise(load_scene(str(glb))).export(str(norm))
    subprocess.run(["blender", "--background", "--threads", "8", "--python", str(RENDER), "--", str(norm),
                    str(out / f"{item}_tmp"), "1024", "48", az], check=True, capture_output=True, text=True, env=env, timeout=1800)
    (out / f"{item}_tmp_az{az}.png").rename(out / f"{item}_input.png")
    print("input", item, flush=True)
