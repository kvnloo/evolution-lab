from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evolution_lab.model_recipe import (
    ModelRecipe,
    load_recipe,
    main,
    render_recreate_script,
    validate_dir,
    validate_recipe,
)
from evolution_lab.receipt import evidence_receipt

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes" / "creative"

GOOD = {
    "recipe_id": "t0_good",
    "modality": "image",
    "base_model_repo": "Tongyi-MAI/Z-Image",
    "base_model_sha": "a" * 40,
    "base_license_spdx": "Apache-2.0",
    "speedup_lever": "turbo-8-step",
    "hardware_target": "m5-max-36gb",
    "region": "local",
    "budget_cap_usd": 0,
    "seed_set": [1, 2, 3],
    "dataset_uri": "file://recipes/creative/data/x.jsonl",
    "dataset_sha256": "b" * 64,
    "privacy_tier": "public-generalist",
    "public_hf_repo": None,
    "active_scratch_uri": "file:///Volumes/scratch/t0",
    "cold_archive_uri": "r2://cold/t0",
    "oracle_gates": [
        {"name": "clip", "kind": "quality", "metric": "clip_score", "floor": 0.28},
        {"name": "lat", "kind": "latency", "metric": "p50_s", "ceiling": 5.0},
    ],
    "receipt_kind": "verified-oss-loop.v1",
    "min_studio_free_gib": 20,
    "command": "python3 -m bench --seeds 1,2,3",
}


def make(**over):
    d = copy.deepcopy(GOOD)
    d.update(over)
    return ModelRecipe.from_dict(d)


def errs(**over):
    return validate_recipe(make(**over))


class ValidateTests(unittest.TestCase):
    def test_good_recipe_has_no_errors(self):
        self.assertEqual(errs(), [])

    def test_bad_enums(self):
        self.assertTrue(errs(modality="audio"))
        self.assertTrue(errs(hardware_target="h100"))
        self.assertTrue(errs(privacy_tier="public"))

    def test_bad_pins(self):
        self.assertTrue(errs(base_model_sha="main"))
        self.assertTrue(errs(dataset_sha256="abc"))

    def test_public_hf_requires_public_tier(self):
        e = errs(privacy_tier="private-cold", public_hf_repo="kvnloo/x")
        self.assertTrue(any("public_hf_repo" in m and "privacy_tier" in m for m in e))

    def test_public_hf_requires_permissive_license(self):
        e = errs(public_hf_repo="kvnloo/x", base_license_spdx="GPL-3.0-only")
        self.assertTrue(any("license" in m for m in e))
        self.assertEqual(errs(public_hf_repo="kvnloo/x"), [])
        for lic in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"):
            self.assertEqual(errs(public_hf_repo="kvnloo/x", base_license_spdx=lic), [])

    def test_private_namespaces_never_reach_public_hf(self):
        for ns in ("maya", "quackles-artifacts", "launch-videos", "forme-showroom",
                   "taste-data", "formcoach-private", "hermes-traces", "z0live-tv",
                   "sci-fi", "cairn-engine", "oss-factory"):
            e = errs(public_hf_repo="kvnloo/x", dataset_uri=f"hf://kvnloo/{ns}")
            self.assertTrue(any("private namespace" in m for m in e), ns)

    def test_private_namespace_in_cold_archive_is_fine(self):
        self.assertEqual(
            errs(privacy_tier="private-cold", cold_archive_uri="r2://quackles-artifacts/x"), []
        )

    def test_noncommercial_flux_rejected(self):
        for s in ("black-forest-labs/FLUX.1-dev", "x/flux2-dev", "Tencent/HunyuanImage"):
            e = errs(base_model_repo=s)
            self.assertTrue(any("non-commercial" in m for m in e), s)

    def test_us_central1_fence(self):
        e = errs(hardware_target="vertex-spot-l4-24gb", region="us-central1", budget_cap_usd=6)
        self.assertTrue(any("us-central1" in m for m in e))
        self.assertEqual(
            errs(hardware_target="vertex-spot-l4-24gb", region="us-east1", budget_cap_usd=6), []
        )

    def test_fp4_on_l4_rejected(self):
        for lever in ("nunchaku-fp4", "NVFP4 quant"):
            e = errs(hardware_target="vertex-spot-l4-24gb", region="us-east1",
                     budget_cap_usd=6, speedup_lever=lever)
            self.assertTrue(any("fp4" in m.lower() for m in e), lever)

    def test_l4_requires_positive_budget(self):
        for b in (0, -1):
            e = errs(hardware_target="vertex-spot-l4-24gb", region="us-east1", budget_cap_usd=b)
            self.assertTrue(any("budget_cap_usd" in m for m in e))

    def test_negative_budget_rejected_anywhere(self):
        self.assertTrue(errs(budget_cap_usd=-0.5))

    def test_expiring_credit_bucket_not_cold(self):
        e = errs(cold_archive_uri="gs://kraj-gpu-credits/archive")
        self.assertTrue(any("kraj-gpu-credits" in m for m in e))
        self.assertEqual(errs(active_scratch_uri="gs://kraj-gpu-credits/scratch"), [])

    def test_cold_archive_must_be_non_expiring_scheme(self):
        self.assertTrue(errs(cold_archive_uri="gs://some-bucket/x"))
        self.assertTrue(errs(cold_archive_uri=""))

    def test_seed_set_required(self):
        self.assertTrue(errs(seed_set=[]))

    def test_oracle_gates_never_speed_only(self):
        speed_only = [{"name": "lat", "kind": "latency", "metric": "p50_s", "ceiling": 5}]
        e = errs(oracle_gates=speed_only)
        self.assertTrue(any("quality" in m for m in e))
        self.assertTrue(errs(oracle_gates=[]))

    def test_quality_only_gate_lacks_latency_or_cost(self):
        q = [{"name": "clip", "kind": "quality", "metric": "clip", "floor": 0.2}]
        e = errs(oracle_gates=q)
        self.assertTrue(any("latency" in m or "cost" in m for m in e))
        self.assertEqual(
            errs(oracle_gates=q + [{"name": "c", "kind": "cost", "metric": "usd", "ceiling": 1}]), []
        )

    def test_min_studio_free_gib(self):
        self.assertTrue(errs(min_studio_free_gib=19))
        self.assertEqual(errs(min_studio_free_gib=20), [])

    def test_missing_field_in_from_dict(self):
        d = copy.deepcopy(GOOD)
        del d["seed_set"]
        with self.assertRaises(ValueError):
            ModelRecipe.from_dict(d)

    def test_unknown_field_rejected(self):
        d = copy.deepcopy(GOOD)
        d["surprise"] = 1
        with self.assertRaises(ValueError):
            ModelRecipe.from_dict(d)


class RenderTests(unittest.TestCase):
    def test_deterministic(self):
        r = make()
        self.assertEqual(render_recreate_script(r), render_recreate_script(make()))

    def test_refuses_invalid_recipe(self):
        with self.assertRaises(ValueError):
            render_recreate_script(make(seed_set=[]))

    def test_script_contents(self):
        s = render_recreate_script(make())
        self.assertTrue(s.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", s)
        self.assertIn("MIN_STUDIO_FREE_GIB=20", s)
        self.assertIn("df -Pk", s)
        self.assertIn("a" * 40, s)
        self.assertIn("b" * 64, s)
        self.assertIn("python3 -m bench --seeds 1,2,3", s)
        self.assertIn("r2://cold/t0", s)

    def test_receipt_keys_match_receipt_module(self):
        s = render_recreate_script(make())
        for key in evidence_receipt():
            self.assertIn(f"{key}:", s)
        self.assertIn("mutation: n/a", s)

    def test_readback_before_delete(self):
        s = render_recreate_script(make())
        self.assertIn("readback", s)
        self.assertLess(s.index("readback"), s.index("rm -rf"))

    def test_shell_syntax_valid(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "recreate.sh"
            p.write_text(render_recreate_script(make()))
            r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_quotes_hostile_values(self):
        s = render_recreate_script(make(command="echo 'hi'; true"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.sh"
            p.write_text(s)
            r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


class ShippedRecipeTests(unittest.TestCase):
    EXPECTED = {
        "c1_mflux_z_image_turbo.json",
        "c2_l4_anyflow2_nunchaku_int4.json",
        "c3_mlx_video_wan22_lightning.json",
        "c4_l4_trellis2_pbr_3d.json",
        "c4_quackles_cycles_denoiser.json",
    }

    def test_five_starters_present_and_valid(self):
        names = {p.name for p in RECIPES.glob("*.json")}
        self.assertEqual(names, self.EXPECTED)
        self.assertEqual(validate_dir(RECIPES), {})

    def test_dataset_sha_matches_in_repo_manifest(self):
        for p in RECIPES.glob("*.json"):
            r = load_recipe(p)
            self.assertTrue(r.dataset_uri.startswith("file://recipes/creative/data/"), p.name)
            data = (ROOT / r.dataset_uri[len("file://"):]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), r.dataset_sha256, p.name)

    def test_spot_recipes_fenced(self):
        for name in ("c2_l4_anyflow2_nunchaku_int4.json", "c4_l4_trellis2_pbr_3d.json"):
            r = load_recipe(RECIPES / name)
            self.assertEqual(r.region, "us-east1")
            self.assertGreater(r.budget_cap_usd, 0)
        self.assertEqual(load_recipe(RECIPES / "c2_l4_anyflow2_nunchaku_int4.json").budget_cap_usd, 6)
        self.assertEqual(load_recipe(RECIPES / "c4_l4_trellis2_pbr_3d.json").budget_cap_usd, 8)

    def test_quackles_stays_private(self):
        r = load_recipe(RECIPES / "c4_quackles_cycles_denoiser.json")
        self.assertEqual(r.privacy_tier, "private-cold")
        self.assertIsNone(r.public_hf_repo)

    def test_validate_dir_reports_bad_file(self):
        with tempfile.TemporaryDirectory() as td:
            bad = copy.deepcopy(GOOD)
            bad["seed_set"] = []
            (Path(td) / "bad.json").write_text(json.dumps(bad))
            (Path(td) / "garbage.json").write_text("{nope")
            out = validate_dir(Path(td))
            self.assertEqual(set(out), {"bad.json", "garbage.json"})


class CliTests(unittest.TestCase):
    def test_validate_ok(self):
        self.assertEqual(main(["validate", str(RECIPES)]), 0)

    def test_validate_fail_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            bad = copy.deepcopy(GOOD)
            bad["region"] = "us-central1"
            bad["hardware_target"] = "vertex-spot-l4-24gb"
            bad["budget_cap_usd"] = 3
            (Path(td) / "bad.json").write_text(json.dumps(bad))
            self.assertEqual(main(["validate", td]), 1)

    def test_recreate_prints_script(self):
        r = subprocess.run(
            [sys.executable, "-m", "evolution_lab.model_recipe", "recreate",
             str(RECIPES / "c1_mflux_z_image_turbo.json")],
            capture_output=True, text=True, cwd=ROOT,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("#!/usr/bin/env bash"))


if __name__ == "__main__":
    unittest.main()
