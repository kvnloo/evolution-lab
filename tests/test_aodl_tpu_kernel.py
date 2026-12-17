"""Offline unit + parity + multi-round theory-loop tests for evolution_lab.aodl_tpu_kernel."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from evolution_lab.aodl_tpu_kernel import (
    BASELINE_SEED_GENOME,
    GAMMA_LEGAL_MASK,
    NUM_GENES,
    NUM_LANES,
    THEORY_PRESETS,
    check_gamma_legal,
    decode_lane_gene_to_hotl,
    encode_hotl_to_lane_gene,
    run_theory_loop,
)
from evolution_lab.aodl_tpu_kernel.search import HAS_JAX, make_synthetic_smoke_env


class TestAodlTpuKernel(unittest.TestCase):
    def test_gamma_mask_rejects_illegal_policies_fail_closed(self) -> None:
        self.assertEqual(check_gamma_legal(BASELINE_SEED_GENOME), [])
        bad_v1 = BASELINE_SEED_GENOME.copy()
        bad_v1[0, 1] = 1
        self.assertTrue(check_gamma_legal(bad_v1))
        bad_crit = BASELINE_SEED_GENOME.copy()
        bad_crit[1, 9] = 0
        self.assertTrue(check_gamma_legal(bad_crit))
        bad_trunc = BASELINE_SEED_GENOME.copy()
        bad_trunc[0, 7] = 0
        self.assertTrue(check_gamma_legal(bad_trunc))
        bad_oss = BASELINE_SEED_GENOME.copy()
        bad_oss[4, 2] = 3
        self.assertTrue(check_gamma_legal(bad_oss))

    def test_human_gate_wired_in_series_on_critical_path(self) -> None:
        for l_idx in (4, 5, 6):
            doc = decode_lane_gene_to_hotl(l_idx, BASELINE_SEED_GENOME[l_idx])
            self.assertEqual(doc["constraints"]["termination"]["on"], "humanGate.approved")
            edges = doc["intentGraph"]["edges"]
            to_receipt = [e["from"] for e in edges if e["to"] == "d_receipt_store"]
            self.assertEqual(to_receipt, ["d_human_approval_gate"])
        for l_idx in (0, 1, 2, 3):
            doc = decode_lane_gene_to_hotl(l_idx, BASELINE_SEED_GENOME[l_idx])
            self.assertEqual(doc["constraints"]["termination"]["on"], "verifier.succeeded")

    def test_bijective_codec_round_trip_all_lanes_and_random(self) -> None:
        for l_idx in range(NUM_LANES):
            doc = decode_lane_gene_to_hotl(l_idx, BASELINE_SEED_GENOME[l_idx])
            self.assertEqual(doc["specVersion"], "0.2")
            rl, rg = encode_hotl_to_lane_gene(doc)
            self.assertEqual(rl, l_idx)
            self.assertTrue(np.array_equal(rg, BASELINE_SEED_GENOME[l_idx]))

        rng = np.random.default_rng(123)
        for _ in range(30):
            l_idx = int(rng.integers(0, NUM_LANES))
            g = np.array(
                [int(rng.choice(np.where(GAMMA_LEGAL_MASK[l_idx, j])[0])) for j in range(NUM_GENES)],
                dtype=np.int32,
            )
            doc = decode_lane_gene_to_hotl(l_idx, g)
            rl, rg = encode_hotl_to_lane_gene(doc)
            self.assertEqual(rl, l_idx)
            self.assertTrue(np.array_equal(rg, g))

    def test_multi_round_theory_loop_numpy_and_jax_if_present(self) -> None:
        env = make_synthetic_smoke_env(seed=5)
        specs = [THEORY_PRESETS["T1_pareto_balanced"], THEORY_PRESETS["T3_zero_escape_v4_everywhere"]]
        for force_np in ([True, False] if HAS_JAX else [True]):
            with tempfile.TemporaryDirectory() as td:
                out = pathlib.Path(td)
                summary = run_theory_loop(
                    env, out, theories=specs, rounds=2, gens=6, pop=16, mc=8, es_iters=6, seed=1, force_numpy=force_np,
                )
                self.assertEqual(len(summary["leaderboard"]), 2)
                ledger_lines = (out / "theory_ledger.jsonl").read_text().splitlines()
                self.assertEqual(len(ledger_lines), 4)
                for ln in ledger_lines:
                    rec = json.loads(ln)
                    self.assertEqual(rec["schema"], "aodl.tpu_observation.v1")
                    self.assertEqual(rec["gamma_violations"], 0)
                t3_doc = json.loads((out / "T3_zero_escape_v4_everywhere" / "round_1" / "01_formal_proof_rl.hotl.json").read_text())
                _, t3_g = encode_hotl_to_lane_gene(t3_doc)
                self.assertEqual(int(t3_g[1]), 4)


if __name__ == "__main__":
    unittest.main()
