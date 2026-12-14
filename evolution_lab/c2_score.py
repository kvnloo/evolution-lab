"""C2 VM step 3: quality scoring. Refuses to run unless the prereg sha256 matches and weights were verified.

  python c2_score.py PREREG.json EXPECTED_PREREG_SHA256
Writes $C2_ROOT/scores.json: {image:{arm:{metric: {mean, per_prompt}}}, video:{...}, unavailable:{metric: reason}}
Metrics that cannot be computed are recorded under `unavailable` with the real error; nothing is imputed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(os.environ.get("C2_ROOT", os.path.expanduser("~/w")))
OUT = ROOT / "out"
PROMPTS = Path(os.environ.get("C2_PROMPTS", os.path.expanduser("~/prompts.jsonl")))
unavailable: dict[str, str] = {}


def prompts(kind):
    rows = [json.loads(x) for x in PROMPTS.read_text().splitlines() if x.strip()]
    return {r["id"]: r for r in rows if r["kind"] == kind}


def arms_on_disk(kind):
    return sorted(p.name for p in (OUT / kind).iterdir() if p.is_dir())


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def guard(name, fn):
    try:
        return fn()
    except Exception as e:  # recorded verbatim
        unavailable[name] = f"{type(e).__name__}: {str(e)[:400]}"
        traceback.print_exc()
        return None


def clip_like(kind_name, model_id, images, texts):
    from transformers import AutoModel, AutoProcessor
    m = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(model_id)
    out = []
    with torch.no_grad():
        for im, tx in zip(images, texts):
            inp = proc(text=[tx], images=im, return_tensors="pt", padding="max_length", truncation=True, max_length=64).to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            ie = m.get_image_features(pixel_values=inp["pixel_values"])
            te = m.get_text_features(input_ids=inp["input_ids"])
            ie = ie.pooler_output if hasattr(ie, "pooler_output") else ie
            te = te.pooler_output if hasattr(te, "pooler_output") else te
            out.append(float(torch.nn.functional.cosine_similarity(ie.float(), te.float()).item()))
    del m
    torch.cuda.empty_cache()
    return out


def image_reward(images, texts):
    import transformers.modeling_utils as _mu
    from transformers.pytorch_utils import apply_chunking_to_forward as _acf
    for _n in ("apply_chunking_to_forward",):  # ImageReward's BLIP imports these from modeling_utils (moved in transformers>=4.50)
        if not hasattr(_mu, _n):
            setattr(_mu, _n, _acf)
    import transformers.pytorch_utils as _pu
    for _n in ("find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(_mu, _n) and hasattr(_pu, _n):
            setattr(_mu, _n, getattr(_pu, _n))
    import ImageReward as RM
    m = RM.load("ImageReward-v1.0", device="cuda")
    out = [float(m.score(t, im)) for im, t in zip(images, texts)]
    del m
    torch.cuda.empty_cache()
    return out


def lpips_pairs(a_list, b_list):
    import lpips
    net = lpips.LPIPS(net="alex").to("cuda").eval()

    def t(x):  # HWC uint8 -> 1CHW [-1,1]
        return (torch.from_numpy(np.asarray(x)).permute(2, 0, 1)[None].float() / 127.5 - 1).to("cuda")
    with torch.no_grad():
        return [float(net(t(a), t(b)).item()) for a, b in zip(a_list, b_list)]


def score_image(P):
    rows = prompts("image")
    res = {}
    base_imgs = {i: Image.open(OUT / "image/base" / f"{i}.png").convert("RGB") for i in rows}
    for arm in arms_on_disk("image"):
        ids = sorted(i for i in rows if (OUT / "image" / arm / f"{i}.png").exists())
        ims = [Image.open(OUT / "image" / arm / f"{i}.png").convert("RGB") for i in ids]
        tx = [rows[i]["prompt"] for i in ids]
        r = {"n": len(ids)}
        for name, fn in (("clip_vit_l14_cosine", lambda: clip_like("clip", "openai/clip-vit-large-patch14", ims, tx)),
                         ("siglip_so400m_cosine", lambda: clip_like("siglip", "google/siglip-so400m-patch14-384", ims, tx)),
                         ("image_reward", lambda: image_reward(ims, tx)),
                         ("lpips_alex_vs_base", lambda: lpips_pairs(ims, [base_imgs[i] for i in ids]))):
            v = guard(name, fn)
            r[name] = {"mean": mean(v) if v else None, "per_prompt": dict(zip(ids, v)) if v else None}
        res[arm] = r
    return res


def score_video(P):
    rows = prompts("video")
    res = {}
    base = {i: np.load(OUT / "video/base" / f"{i}.npy") for i in rows}
    for arm in arms_on_disk("video"):
        ids = sorted(i for i in rows if (OUT / "video" / arm / f"{i}.npy").exists())
        vids = {i: np.load(OUT / "video" / arm / f"{i}.npy") for i in ids}
        per = {}
        for i in ids:
            v = guard("video_lpips", lambda: lpips_pairs(list(vids[i]), list(base[i])))
            per[i] = mean(v)
        res[arm] = {"n": len(ids), "per_frame_lpips_alex_vs_base": {"mean": mean(per.values()), "per_prompt": per}}
    return res


def vbench_subset(kind_dir):
    """4-dim VBench subset on mp4s. Needs `vbench`; its failure is recorded, not imputed."""
    from vbench import VBench
    out = {}
    for arm in arms_on_disk("video"):
        d = OUT / "video" / arm
        vb = VBench(torch.device("cuda"), str(Path(os.environ.get("C2_VBENCH_INFO", "VBench_full_info.json"))), str(ROOT / "vbench_out"))
        r = vb.evaluate(videos_path=str(d), name=f"c2_{arm}", dimension_list=["subject_consistency", "motion_smoothness", "aesthetic_quality", "imaging_quality"],
                        mode="custom_input")
        out[arm] = {k: float(v[0]) for k, v in r.items()}
        out[arm]["vbench_subset_mean"] = mean(out[arm].values())
    return out


def main(prereg_path, expected_sha):
    got = hashlib.sha256(Path(prereg_path).read_bytes()).hexdigest()
    assert got == expected_sha, f"prereg sha mismatch {got} != {expected_sha}; refusing to score"
    wv = json.loads((ROOT / "weights_verified.json").read_text())
    assert wv["ok"], "weights not verified; refusing to score"
    scores = {"prereg_sha256": got, "weights_manifest_sha256": wv["manifest_sha256"], "image": score_image(None), "video": score_video(None)}
    vb = guard("vbench", lambda: vbench_subset(None))
    if vb:
        for arm, d in vb.items():
            scores["video"].setdefault(arm, {})["vbench"] = d
    scores["unavailable"] = unavailable
    (ROOT / "scores.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores, indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
