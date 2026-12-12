"""Score one predicted GLB against its ground-truth GLB. CPU only; runs locally.

Metrics (all in a frame where the GT bbox diagonal == 1):
  chamfer_distance   mean of the two directed mean nearest-neighbour distances (20k pts each), after alignment
  f_score            at tau = 0.05 (precision/recall on the same samples)
  watertight_ratio   fraction of edges shared by exactly two faces, after vertex merge (1.0 == closed manifold)
  is_watertight      trimesh closed-mesh test (reported next to the ratio)
  pbr_channel_coverage  fraction of {baseColor, metallicRoughness, normal} textures present and non-constant
  lpips              mean AlexNet LPIPS over fixed views of GT vs aligned prediction (Blender/Cycles renders)
Alignment: best of the 24 proper cube rotations by chamfer on 4k pts, refined by 30-iter ICP (no scale), after
bbox-diagonal + centroid-of-bbox normalisation. Models emit different canonical frames; this removes that nuisance only.
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

TAU = 0.05
VIEWS = "0,90,180,270"
RENDER = Path(__file__).with_name("c4_render_views.py")


def load_scene(path: str) -> trimesh.Scene:
    s = trimesh.load(path, force="scene")
    return s


def normalise(scene: trimesh.Scene, ref_scale=None):
    """Center bbox at origin, scale so bbox diagonal == 1. Returns (scene copy, transform)."""
    s = scene.copy()
    lo, hi = s.bounds
    c, diag = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    T = np.eye(4)
    T[:3, :3] *= 1.0 / diag
    T[:3, 3] = -c / diag
    s.apply_transform(T)
    return s


def merged(scene: trimesh.Scene) -> trimesh.Trimesh:
    return trimesh.util.concatenate(scene.dump())


def rotations24() -> list[np.ndarray]:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, p in enumerate(perm):
                R[i, p] = signs[i]
            if np.linalg.det(R) > 0:
                out.append(R)
    assert len(out) == 24
    return out


def chamfer(a: np.ndarray, b: np.ndarray, tau: float = TAU):
    ta, tb = cKDTree(a), cKDTree(b)
    d_ab, d_ba = tb.query(a)[0], ta.query(b)[0]
    p, r = float((d_ab < tau).mean()), float((d_ba < tau).mean())
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return float((d_ab.mean() + d_ba.mean()) / 2), f


def align(pred: trimesh.Trimesh, gt_pts_small: np.ndarray, gt_pts: np.ndarray, rng_seed=0):
    P_small = pred.sample(4000, seed=rng_seed) if hasattr(pred, "sample") else None
    best = None
    for R in rotations24():
        c, _ = chamfer(P_small @ R.T, gt_pts_small)
        if best is None or c < best[0]:
            best = (c, R)
    T = np.eye(4)
    T[:3, :3] = best[1]
    pts = pred.sample(20000, seed=rng_seed)
    try:
        M, _, _ = trimesh.registration.icp(pts @ best[1].T, gt_pts, max_iterations=30, scale=False, reflection=False)
        T = M @ T
    except Exception:
        pass
    return T


def pbr_coverage(scene: trimesh.Scene) -> tuple[float, dict]:
    have = {"baseColor": False, "metallicRoughness": False, "normal": False}
    for g in scene.geometry.values():
        m = getattr(getattr(g, "visual", None), "material", None)
        if m is None:
            continue
        for key, attr in (("baseColor", "baseColorTexture"), ("metallicRoughness", "metallicRoughnessTexture"),
                          ("normal", "normalTexture")):
            img = getattr(m, attr, None)
            if img is not None and float(np.asarray(img.convert("RGB"), dtype=np.float32).std()) > 1.0:
                have[key] = True
    return sum(have.values()) / 3.0, have


def edge_manifold_ratio(m: trimesh.Trimesh) -> float:
    m = m.copy()
    m.merge_vertices(merge_tex=True, merge_norm=True)
    e = np.sort(m.edges, axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return float((counts == 2).mean()) if len(counts) else 0.0


def lpips_views(gt_glb: str, pred_glb: str, work: Path) -> float:
    import lpips
    import torch
    from PIL import Image
    for tag, glb in (("gt", gt_glb), ("pred", pred_glb)):
        subprocess.run(["blender", "--background", "--threads", "8", "--python", str(RENDER), "--", glb,
                        str(work / tag), "256", "24", VIEWS], check=True, capture_output=True, text=True, timeout=900)
    net = lpips.LPIPS(net="alex", verbose=False)
    vals = []
    for az in VIEWS.split(","):
        ims = [torch.from_numpy(np.asarray(Image.open(work / f"{t}_az{az}.png").convert("RGB"), dtype=np.float32) / 127.5 - 1)
               .permute(2, 0, 1)[None] for t in ("gt", "pred")]
        with torch.no_grad():
            vals.append(float(net(*ims)))
    return float(np.mean(vals))


def score(gt_glb: str, pred_glb: str, work: str, do_lpips: bool = True) -> dict:
    wd = Path(work)
    wd.mkdir(parents=True, exist_ok=True)
    gt = normalise(load_scene(gt_glb))
    pr_raw = load_scene(pred_glb)
    pr = normalise(pr_raw)
    gm, pm = merged(gt), merged(pr)
    gt_pts = gm.sample(20000, seed=1)
    T = align(pm, gt_pts[:4000], gt_pts)
    pr.apply_transform(T)
    pm = merged(pr)
    cd, f = chamfer(pm.sample(20000, seed=2), gt_pts)
    cov, have = pbr_coverage(pr_raw)
    out = {"chamfer_distance": cd, "f_score": f, "watertight_ratio": edge_manifold_ratio(pm),
           "is_watertight": bool(pm.is_watertight), "pbr_channel_coverage": cov, "pbr_channels": have,
           "n_faces": int(len(pm.faces)), "tau": TAU}
    if do_lpips:
        gt.export(str(wd / "gt_norm.glb"))
        pr.export(str(wd / "pred_aligned.glb"))
        out["lpips"] = lpips_views(str(wd / "gt_norm.glb"), str(wd / "pred_aligned.glb"), wd)
    return out


if __name__ == "__main__":
    gt_glb, pred_glb = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(score(gt_glb, pred_glb, d, do_lpips="--no-lpips" not in sys.argv), indent=1))
