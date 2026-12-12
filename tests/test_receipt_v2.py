"""ReceiptV2 / Kerdoios outcome contract. Stdlib unittest, no network."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path

from evolution_lab import receipt_v2 as rv
from evolution_lab.cli import main
from evolution_lab.meta_allocator import HypothesisNode, MetaAllocator

FIX = Path(__file__).resolve().parent / "fixtures"
# Field names of kerdoios.observed.Observation.to_dict() (kvnloo/kerdoios), pinned here.
KERDOIOS_OBSERVED_KEYS = {
    "provider", "model", "task_type", "completed", "actual_cost", "retried", "reason", "recorded_at",
    "capability_id", "input_tokens", "output_tokens", "cached_input_tokens", "context_tokens", "latency_ms",
    "fallback_count", "quota_before", "quota_after", "execution_completed", "verified_success", "harness_id",
    "session_id", "process_id", "trace_id", "turn_id", "bridge_generation", "build_id", "quota_group",
    "baseline_tokens", "actual_tokens", "measurement_state", "state_reason",
}


def dec(**kw):
    base = dict(repo="a/b", resolved_tier="TIER2", critic_agreed=True, shadow_audited=True, defects=[],
                frontier_tokens_used=0, frontier_tokens_saved_est=4000, latency_ms=12.0, models_used=["m"])
    base.update(kw)
    return base


def alloc():
    m = MetaAllocator()
    m.register_hardware("local-cpu", "local")
    return m


class ParityReplay(unittest.TestCase):
    """Receipts minted by the prototype must verify byte-for-byte under the canonical module."""

    def rows(self, name):
        return [json.loads(x) for x in (FIX / name).read_text().splitlines() if x.strip()]

    def test_every_fixture_row_verifies_and_rehashes(self):
        total = 0
        for name in ("kerdoios_spine_receipt.jsonl", "kerdoios_real_row.jsonl"):
            res = rv.verify_file(str(FIX / name))
            self.assertEqual(res["rows"], res["verified_ok"], (name, res))
            self.assertGreater(res["rows"], 0)
            for d in self.rows(name):
                total += 1
                self.assertEqual(rv.verify_row(d), (True, "ok"))
                self.assertEqual(rv.ReceiptV2.from_dict(d).canonical_hash(), d["evidence_hash"])
                self.assertEqual(dataclasses.asdict(rv.ReceiptV2.from_dict(d)), d)   # no field drift
        self.assertEqual(total, 2)

    def test_fixture_rows_ingest_without_tamper_flag(self):
        m = alloc()
        for name in ("kerdoios_spine_receipt.jsonl", "kerdoios_real_row.jsonl"):
            for d in self.rows(name):
                self.assertNotEqual(m.ingest(rv.ReceiptV2.from_dict(d)), "UNVERIFIED_NO_OBS", d["receipt_id"])


class Contract(unittest.TestCase):
    def test_verified_roundtrip_and_tamper(self):
        r = rv.receipt_from_decision(dec(), aa_noise_pct=1.0)
        self.assertTrue(r.verified and r.evidence_hash)
        d = json.loads(json.dumps(dataclasses.asdict(r)))
        self.assertEqual(rv.verify_row(d), (True, "ok"))
        d["speedup_ratio"] = 99.0
        self.assertEqual(rv.verify_row(d), (False, "hash_mismatch"))

    def test_verify_row_reasons(self):
        r = rv.ReceiptV2("x", verified=True)
        self.assertEqual(rv.verify_row(dataclasses.asdict(r)), (False, "missing_hash"))
        self.assertEqual(rv.verify_row(dataclasses.asdict(rv.ReceiptV2("y"))), (False, "not_verified"))

    def test_unaudited_is_unverified_and_hashless(self):
        r = rv.receipt_from_decision(dec(shadow_audited=False), aa_noise_pct=1.0)
        self.assertFalse(r.verified)
        self.assertEqual(r.evidence_hash, "")
        self.assertEqual(alloc().ingest(r), "UNVERIFIED_NO_OBS")

    def test_infra_is_censored_not_null(self):
        r = rv.receipt_from_decision(dec(critic_agreed=None, defects=["critic_http_unavailable"]), aa_noise_pct=1.0)
        self.assertTrue(r.preempted_or_infra_fail)
        self.assertFalse(rv.promotable(r, True))
        m = alloc()
        self.assertEqual(m.ingest(r), "CENSORED")
        self.assertEqual(m.nodes[rv.DEFAULT_NODE].n_obs, 0)

    def test_promotable_requires_measured_passing_aa(self):
        self.assertFalse(rv.promotable(rv.receipt_from_decision(dec())))
        self.assertFalse(rv.promotable(rv.receipt_from_decision(dec(), aa_noise_pct=29.5)))
        self.assertTrue(rv.promotable(rv.receipt_from_decision(dec(), aa_noise_pct=2.0)))
        self.assertTrue(rv.promotable(rv.receipt_from_decision(dec(), aa_noise_pct=29.5), aa_gate_passed=True))

    def test_promotable_rejects_tampered_hash(self):
        r = rv.receipt_from_decision(dec(), aa_noise_pct=2.0)
        r.speedup_ratio = 50.0
        self.assertFalse(rv.promotable(r, True))

    def test_decision_accepts_objects(self):
        class D:
            repo, resolved_tier, critic_agreed, shadow_audited = "a/b", "T", True, True
            defects, frontier_tokens_used, frontier_tokens_saved_est, latency_ms, models_used = [], 10, 30, 5, []
        r = rv.receipt_from_decision(D(), aa_noise_pct=1.0)
        self.assertEqual(r.speedup_ratio, 4.0)
        self.assertTrue(r.verified)

    def test_convert_legacy_idempotent_and_verify_file(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = str(Path(d) / "o.jsonl"), str(Path(d) / "r.jsonl")
            rows = [{"ts": 1, "repo": "a/b", "tier_id": "t", "critic_agreed": True, "shadow_audited": True},
                    {"ts": 2, "repo": "c/d", "tier_id": "t", "critic_agreed": False, "shadow_audited": False},
                    {"ts": 3, "repo": "e/f"}]
            Path(src).write_text("\n".join(json.dumps(x) for x in rows) + "\n")
            self.assertEqual(rv.convert_legacy(src, dst)["added"], 2)
            self.assertEqual(rv.convert_legacy(src, dst)["added"], 0)
            v = rv.verify_file(dst)
            self.assertEqual((v["rows"], v["verified_ok"]), (2, 1))

    def test_verify_file_counts_legacy_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "m.jsonl")
            rv.append_receipt(p, rv.receipt_from_decision(dec(), aa_noise_pct=1.0))
            with open(p, "a") as f:
                f.write('{"repo": "a/b", "critic_agreed": true}\n')
            v = rv.verify_file(p)
            self.assertEqual((v["rows"], v["verified_ok"], v["legacy_rows"]), (1, 1, 1))


class ObservedBridge(unittest.TestCase):
    def test_keys_are_a_subset_of_kerdoios_observation(self):
        for r in (rv.receipt_from_decision(dec(), aa_noise_pct=1.0),
                  rv.receipt_from_decision(dec(shadow_audited=False)),
                  rv.receipt_from_decision(dec(critic_agreed=None, defects=["critic_x_unavailable"]))):
            o = rv.to_kerdoios_observed(r, provider="p", model="m", task_type="cascade")
            self.assertLessEqual(set(o), KERDOIOS_OBSERVED_KEYS)
            self.assertEqual(json.loads(json.dumps(o)), o)

    def test_verified_infra_and_unverified_states(self):
        ok = rv.to_kerdoios_observed(rv.receipt_from_decision(dec(frontier_tokens_used=10), aa_noise_pct=1.0),
                                     provider="p", model="m")
        self.assertEqual((ok["completed"], ok["execution_completed"], ok["verified_success"],
                          ok["measurement_state"]), (True, True, True, "complete"))
        self.assertEqual((ok["baseline_tokens"], ok["actual_tokens"]), (4010, 10))
        bad = rv.to_kerdoios_observed(rv.receipt_from_decision(dec(critic_agreed=False), aa_noise_pct=1.0),
                                      provider="p", model="m")
        self.assertIs(bad["verified_success"], False)
        infra = rv.to_kerdoios_observed(
            rv.receipt_from_decision(dec(critic_agreed=None, defects=["critic_http_unavailable"])),
            provider="p", model="m")
        self.assertEqual((infra["completed"], infra["measurement_state"]), (False, "failed"))
        self.assertIsNone(infra["verified_success"])
        unv = rv.to_kerdoios_observed(rv.receipt_from_decision(dec(shadow_audited=False)), provider="p", model="m")
        self.assertEqual((unv["measurement_state"], unv["verified_success"]), ("partial", None))

    def test_fixture_row_bridges(self):
        d = json.loads((FIX / "kerdoios_real_row.jsonl").read_text().splitlines()[0])
        o = rv.to_kerdoios_observed(rv.ReceiptV2.from_dict(d), provider="kerdoios", model="cascade")
        self.assertIs(o["verified_success"], False)      # critic disagreed on the real row
        self.assertEqual(o["recorded_at"], d["ts"])


class Cli(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(argv))
        return code, buf.getvalue()

    def test_receipt_v2_verify(self):
        code, out = self.run_cli("receipt-v2-verify", str(FIX / "kerdoios_real_row.jsonl"))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["verified_ok"], 1)

    def test_receipt_v2_verify_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.jsonl"
            row = json.loads((FIX / "kerdoios_real_row.jsonl").read_text())
            row["best_metric"] = 1.0
            bad.write_text(json.dumps(row) + "\n")
            self.assertEqual(self.run_cli("receipt-v2-verify", str(bad))[0], 1)
            empty = Path(d) / "empty.jsonl"
            empty.write_text("")
            self.assertEqual(self.run_cli("receipt-v2-verify", str(empty))[0], 1)


if __name__ == "__main__":
    unittest.main()
