"""C2 freeze: pin HF revisions + LFS sha256 oids, write the preregistration. Stdlib only, runs locally.

`python3 -m evolution_lab.c2_prereg build OUT_DIR`  -> OUT_DIR/{weights_manifest.json,prereg.json}
The VM runner (c2_runner.py) refuses to generate unless every downloaded file matches weights_manifest.json,
and c2_score.py refuses to score unless prereg.json's sha256 equals the one recorded at generation time.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

PINS = {
    "image_base": ("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6"),
    "image_int4": ("nunchaku-ai/nunchaku-z-image-turbo", "ca6bac69c3b0b2bdd31ca5196bf87c5f2a9eaedf"),
    "video_base": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635"),
}
INT4_FILE = "svdq-int4_r32-z-image-turbo.safetensors"   # INT4 only; the fp4 files are never fetched (sm89 has no FP4)
SKIP = ("assets/", ".gitattributes", "README.md")

IMAGE_ARMS = ["base", "int4", "sage", "magcache", "int4+sage", "int4+magcache"]
VIDEO_ARMS = ["base", "sage", "magcache", "sage+magcache"]
NA_ARMS = {
    "anyflow2_image": "AnyFlow2 LoRAs exist only for FLUX.1-dev (excluded: non-commercial weights), FLUX.3-Klein, Wan2.1-14B, H3; none for Z-Image.",
    "anyflow2_video": "AnyFlow2 adapter is Wan2.1-T2V-14B (28 GB bf16, does not fit a 24 GB L4); none for Wan2.2-TI2V-5B.",
    "int4_video": "No INT4 SVDQuant checkpoint for Wan2.2-5B exists (only NVFP4, unsupported on sm89 and forbidden here); quantizing it ourselves is out of the $6 budget.",
    "int4_zimage_base": "nunchaku ships INT4 only for Z-Image-Turbo, so the image model under test is Z-Image-Turbo, not undistilled Z-Image.",
    "teacache": "No published TeaCache coefficients for Z-Image-Turbo or Wan2.2-5B; MagCache (calibrated in-run, see runner) is the caching arm.",
    "taylorseer": "excluded by task (GPL).",
}


def _get(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def tree(repo: str, rev: str) -> dict[str, dict]:
    out = {}
    for e in _get(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"):
        if e["type"] != "file" or e["path"].startswith(SKIP) or e["path"] in SKIP:
            continue
        out[e["path"]] = {"size": e["size"], "sha256": e["lfs"]["oid"] if "lfs" in e else None, "git_oid": e["oid"]}
    return out


def build_manifest() -> dict:
    m = {}
    for key, (repo, rev) in PINS.items():
        files = tree(repo, rev)
        if key == "image_int4":
            files = {k: v for k, v in files.items() if k == INT4_FILE or not k.endswith(".safetensors")}
            assert INT4_FILE in files and "fp4" not in "".join(files), files.keys()
        m[key] = {"repo": repo, "revision": rev, "files": files}
    return m


def build_prereg(manifest_sha: str, prompts_sha: str) -> dict:
    return {
        "recipe_id": "c2_l4_anyflow2_nunchaku_int4",
        "hardware": "1x NVIDIA L4 24GB (sm89), Spot, us-east1 -> us-west4 -> us-west1",
        "weights_manifest_sha256": manifest_sha,
        "prompts_sha256": prompts_sha,
        "image": {"model": "Tongyi-MAI/Z-Image-Turbo", "res": [1024, 1024], "steps": 8, "guidance": 0.0, "arms": IMAGE_ARMS,
                  "n_prompts": 8, "latency_def": "wall seconds of denoise+VAE decode, prompt embeds precomputed, cuda-synced"},
        "video": {"model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "res": [480, 832], "frames": 25, "steps": 20, "guidance": 5.0, "arms": VIDEO_ARMS,
                  "n_prompts": 4, "latency_def": "wall seconds of denoise+VAE decode, prompt embeds precomputed, cuda-synced"},
        "ordering": "per (prompt, non-base arm) one block: ABBA on even prompt ids, BAAB on odd (A=base, B=arm); 1 untimed warmup per arm",
        "metrics": {"image": ["clip_vit_l14_cosine", "siglip_so400m_cosine", "image_reward", "lpips_alex_vs_base_same_seed"],
                    "video": ["vbench_subset_mean(subject_consistency,motion_smoothness,aesthetic_quality,imaging_quality)",
                              "per_frame_lpips_alex_vs_base_same_seed"],
                    "systems": ["p50_latency_s", "peak_vram_gib (torch.cuda.max_memory_allocated)"]},
        "gates": {"clip_floor": 0.28, "lpips_ceiling": 0.35, "vbench_floor": 0.75, "p50_latency_ceiling_s": 4.0, "spend_ceiling_usd": 6.0},
        "gate_notes": "vbench_total in the recipe is the 16-dim VBench total; we compute a 4-dim subset, so the 0.75 floor is applied to the subset mean and labelled so. Latency gate is applied per arm as stated even though 1024^2 on L4 may fail it for every arm; failing is reported, not hidden.",
        "decision_rule": "An arm 'passes' iff all applicable gates hold. 'Speedup' = base_p50 / arm_p50 on the same box in the same run. No threshold changes after generation.",
        "magcache": "mag_ratios calibrated by diffusers MagCacheConfig(calibrate=True) on a held-out prompt/seed (id 99), frozen before the timed runs; retention_ratio and threshold fixed in runner CONFIG.",
        "not_applicable": NA_ARMS,
        "excluded": ["TaylorSeer (GPL)", "FLUX.1-dev weights", "NVFP4/FP4 checkpoints"],
    }


def sha(path_or_bytes) -> str:
    b = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    a = argv or sys.argv[1:]
    assert a and a[0] == "build", "usage: build OUT_DIR PROMPTS_JSONL"
    out = Path(a[1]); out.mkdir(parents=True, exist_ok=True)
    man = json.dumps(build_manifest(), indent=1, sort_keys=True).encode()
    (out / "weights_manifest.json").write_bytes(man)
    pre = build_prereg(sha(man), sha(a[2]))
    (out / "prereg.json").write_text(json.dumps(pre, indent=1, sort_keys=True))
    print(json.dumps({"weights_manifest_sha256": sha(man), "prereg_sha256": sha(out / "prereg.json")}))


if __name__ == "__main__":
    main()
