"""Domain-agnostic meta allocator. Stdlib unittest + numpy, no network, no GPU."""
from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np

from evolution_lab import meta_allocator as ma
from evolution_lab.cli import main
from evolution_lab.meta_allocator import HypothesisNode, MetaAllocator, Pricing
from evolution_lab.receipt_v2 import ReceiptV2

ROOT = Path(__file__).resolve().parents[1]
D_BEFORE, D_AFTER = date(2026, 12, 21), date(2026, 12, 22)
PRICING = Pricing(hour_usd={"edge": 4.0, "local": 1.0, "cloud": 0.0}, verify_hour_usd=4.0,
                  credit_discounts=[{"platform": "cloud", "mult": 0.02, "through": "2026-12-21"}])


def node(nid, **kw):
    base = dict(lane="lane-a", mechanism_family=nid, hardware_target="edge-box",
                roofline_ceiling_x=4.0, current_measured_x=1.0, quality_floor=0.95)
    base.update(kw)
    return HypothesisNode(nid, **base)


def fresh():
    m = MetaAllocator(pricing=PRICING)
    m.register_hardware("edge-box", "edge")
    m.register_hardware("cloud-gpu", "cloud")
    return m


def rec(rid, nid, **kw):
    kw.setdefault("verified", True)
    return ReceiptV2(rid, node_id=nid, **kw)


class H0TypeI(unittest.TestCase):
    def test_false_promote_rate_10k_trials_three_noise_shapes(self):
        mc = ma.h0_monte_carlo(trials=10000, length=20, seed=7)
        self.assertEqual(mc["trials"], 10000)
        for k in ("gaussian", "student_t3", "rademacher"):
            self.assertLess(mc[k], 0.05, (k, mc))
        self.assertLess(mc["max_rate"], 0.05)

    def test_aa_29_5_noise_rejects_small_gains(self):
        """29.5% is a greedy match rate used as A/A noise: seven +2% wins must not promote."""
        m = fresh()
        m.propose(node("tiny"))
        for i in range(7):
            m.ingest(rec(f"r{i}", "tiny", speedup_ratio=1.02, baseline_aa_noise_pct=29.5))
        n = m.nodes["tiny"]
        self.assertNotEqual(n.status, "PROMOTE")
        self.assertLess(n.e_value, 1.2)
        self.assertEqual(n.n_obs, 7)
        mc = ma.h0_monte_carlo(trials=2000, length=20, seed=3, noise_pct=29.5)
        self.assertLess(mc["max_rate"], 0.05)

    def test_through_ingest_path(self):
        rng = np.random.default_rng(11)
        promoted = 0
        for _ in range(1000):
            m = fresh()
            m.propose(node("h0", quality_floor=0.0))
            for i in range(20):
                s = math.exp(rng.normal(0, ma.paired_sigma(5.0)))
                if m.ingest(rec(f"r{i}", "h0", speedup_ratio=s, baseline_aa_noise_pct=5.0)) == "PROMOTE":
                    promoted += 1
                    break
                if m.nodes["h0"].status != "EXPLORE":
                    break
        self.assertLess(promoted / 1000, 0.05)

    def test_factor_expectation_le_one(self):
        rng = np.random.default_rng(3)
        sp = ma.paired_sigma(29.5)
        x = np.clip(rng.normal(0, sp, 400000) / (ma.K_NOISE * sp) - ma.MARGIN_Z, -1, 1)
        self.assertLess(x.mean(), 0.0)
        for lam in ma.LAMBDAS:
            self.assertLessEqual((1 + lam * x).mean(), 1.0)
            self.assertTrue(((1 + lam * x) > 0).all())

    def test_real_effect_promotes(self):
        m = fresh()
        m.propose(node("real", quality_floor=0.0))
        res = [m.ingest(rec(f"r{i}", "real", speedup_ratio=1.5, baseline_aa_noise_pct=1.0)) for i in range(6)]
        self.assertIn("PROMOTE", res)

    def test_missing_noise_fails_closed(self):
        self.assertEqual(ma.reward_x(0.0198, None), ma.reward_x(0.0198, ma.UNKNOWN_NOISE_PCT))
        self.assertLess(ma.reward_x(0.0198, None), ma.reward_x(0.0198, 1.0))

    def test_ebh(self):
        self.assertEqual(ma.ebh({"a": 100.0, "b": 1.0, "c": 0.5}), ["a"])
        self.assertEqual(ma.ebh({"a": 10.0, "b": 1.0}), [])


class QualityFloor(unittest.TestCase):
    def test_fast_but_broken_is_killed_with_negative_utility(self):
        m = fresh()
        m.propose(node("broken"))
        res = m.ingest(rec("r0", "broken", speedup_ratio=3.0, quality_baseline=0.97, quality_candidate=0.50,
                           baseline_aa_noise_pct=1.0))
        n = m.nodes["broken"]
        self.assertEqual(res, "QUALITY_FAIL")
        self.assertEqual(n.status, "FALSIFIED_KILL")
        self.assertTrue(n.graveyard_reason.startswith("QUALITY_FAIL"))
        self.assertLess(n.mu, 0.0)
        self.assertIn("broken", m.graveyard)
        self.assertNotIn("broken", [r["id"] for r in m.rank()])

    def test_quality_loss_without_breach_is_signed(self):
        m = fresh()
        m.propose(node("lossy", quality_floor=0.80))
        prior = m.nodes["lossy"].mu
        m.ingest(rec("r0", "lossy", speedup_ratio=1.10, quality_baseline=1.0, quality_candidate=0.97,
                     baseline_aa_noise_pct=1.0))
        self.assertEqual(m.nodes["lossy"].status, "EXPLORE")
        self.assertLess(m.nodes["lossy"].mu, prior)

    def test_speed_cannot_buy_back_quality(self):
        m = fresh()
        m.propose(node("q", quality_floor=0.5))
        mu0 = m.nodes["q"].mu
        m.ingest(rec("q1", "q", speedup_ratio=3.0, quality_baseline=0.96, quality_candidate=0.93,
                     baseline_aa_noise_pct=1.0))
        self.assertLessEqual(m.nodes["q"].mu, mu0 + 1e-12)

    def test_ingest_after_kill_is_ignored(self):
        m = fresh()
        m.propose(node("k"))
        m.ingest(rec("a", "k", speedup_ratio=3, quality_candidate=0.1))
        self.assertEqual(m.ingest(rec("b", "k", speedup_ratio=3)), "IGNORED_FALSIFIED_KILL")

    def test_futility_kills_consistent_regression(self):
        m = fresh()
        m.propose(node("slow", quality_floor=0.0))
        res = [m.ingest(rec(f"r{i}", "slow", speedup_ratio=0.6, baseline_aa_noise_pct=1.0)) for i in range(8)]
        self.assertIn("FALSIFIED_KILL", res)
        self.assertTrue(m.nodes["slow"].graveyard_reason.startswith("FUTILITY"))


class Censoring(unittest.TestCase):
    def test_preemption_invariance(self):
        """Preemptions and infra failures leave the posterior, e-values and council counters bit-identical."""
        m = fresh()
        m.propose(node("spot"))
        n = m.nodes["spot"]
        mu0, var0, e0, f0 = n.mu, n.var, list(n.e_promote), list(n.e_futility)
        for i in range(3):
            self.assertEqual(m.ingest(rec(f"p{i}", "spot", hardware_sku="cloud-gpu",
                                          preempted_or_infra_fail=True, speedup_ratio=0.01)), "CENSORED")
        self.assertEqual((n.mu, n.var, n.e_promote, n.e_futility, n.n_obs), (mu0, var0, e0, f0, 0))
        self.assertEqual(n.infra_retries, 3)
        self.assertEqual(n.status, "EXPLORE")
        self.assertEqual((m.experiments_since_council, m.consecutive_nonkeep), (0, 0))

    def test_status_strings_also_censor(self):
        m = fresh()
        m.propose(node("s"))
        for st in ("preempted", "infra_fail", "oom"):
            self.assertEqual(m.ingest(rec(f"x{st}", "s", status=st)), "CENSORED")

    def test_unverified_is_no_observation(self):
        m = fresh()
        m.propose(node("u"))
        mu0 = m.nodes["u"].mu
        for i in range(10):
            self.assertEqual(m.ingest(ReceiptV2(f"u{i}", node_id="u", speedup_ratio=0.1)), "UNVERIFIED_NO_OBS")
        self.assertEqual((m.nodes["u"].mu, m.nodes["u"].status), (mu0, "EXPLORE"))

    def test_tampered_hash_is_unverified(self):
        m = fresh()
        m.propose(node("t"))
        r = ReceiptV2("t0", node_id="t", speedup_ratio=2.0, verified=True, evidence_hash="deadbeef")
        self.assertEqual(m.ingest(r), "UNVERIFIED_NO_OBS")

    def test_retry_exhaustion_blocks_reopenably(self):
        m = fresh()
        m.propose(node("b"))
        for i in range(ma.MAX_INFRA_RETRIES):
            m.ingest(rec(f"p{i}", "b", status="preempted"))
        self.assertEqual(m.nodes["b"].status, "CENSORED_BLOCKED")
        self.assertNotIn("b", m.graveyard)

    def test_duplicate_receipt(self):
        m = fresh()
        m.propose(node("d"))
        m.ingest(rec("x", "d", speedup_ratio=1.1))
        self.assertEqual(m.ingest(rec("x", "d", speedup_ratio=1.1)), "DUPLICATE")

    def test_noisy_aa_holds_promotion(self):
        m = fresh()
        m.propose(node("x", roofline_ceiling_x=10.0, quality_floor=0.5))
        m.ingest(rec("r0", "x", speedup_ratio=4.0, baseline_aa_noise_pct=2.5))
        n = m.nodes["x"]
        n.e_promote = [1e6] * len(n.e_promote)
        self.assertEqual(m.ingest(rec("rN", "x", speedup_ratio=4.0, baseline_aa_noise_pct=29.5)), "AA_HELD")
        self.assertNotEqual(n.status, "PROMOTE")
        self.assertEqual(m.ingest(rec("rP", "x", speedup_ratio=4.0, baseline_aa_noise_pct=2.5)), "PROMOTE")

    def test_measurement_threshold_promotes_and_is_not_a_nonkeep(self):
        m = fresh()
        m.propose(node("meas", node_kind="measurement"))
        self.assertEqual(m.ingest(rec("a", "meas")), "UPDATED")
        self.assertEqual(m.consecutive_nonkeep, 0)
        self.assertEqual(m.ingest(rec("b", "meas", extra={"threshold_met": True})), "PROMOTE")
        m.propose(node("meas2", node_kind="measurement"))
        self.assertEqual(m.ingest(ReceiptV2("c", node_id="meas2", extra={"threshold_met": True})),
                         "UNVERIFIED_NO_OBS")


class RegistryAndPriors(unittest.TestCase):
    def test_dynamic_lane_and_unknown_hardware_fail_closed(self):
        m = fresh()
        m.propose(node("newlane", lane="photonic", hardware_target="quantum-box"))
        self.assertIn("photonic", m.lanes)
        self.assertEqual(m.platform("quantum-box"), "unknown")
        self.assertEqual(m.transferability(m.nodes["newlane"], "edge"), 0.0)
        self.assertEqual(m.ingest(rec("a", "auto-x", hardware_sku="tpu-v9", speedup_ratio=1.1)), "UPDATED")
        self.assertIn("tpu-v9", m.hardware)

    def test_roofline_headroom_prior(self):
        m = fresh()
        m.propose(node("roomy", roofline_ceiling_x=100.0))
        m.propose(node("tight", roofline_ceiling_x=1.1))
        a, b = m.nodes["roomy"], m.nodes["tight"]
        self.assertAlmostEqual(a.mu, ma.PRIOR_SHRINK * math.log(100.0))
        self.assertAlmostEqual(b.headroom_ratio, 1.1)
        self.assertGreater(a.mu, b.mu)
        self.assertGreater(a.var, b.var)
        rows = {r["id"]: r for r in m.rank()}
        self.assertGreater(rows["roomy"]["abab"], rows["tight"]["abab"])

    def test_above_ceiling_triggers_council(self):
        m = fresh()
        m.propose(node("weird", roofline_ceiling_x=1.0, current_measured_x=1.3))
        self.assertTrue(m.due_council_check()["due"])

    def test_thompson_explores_and_is_seeded(self):
        m = fresh()
        for i, c in enumerate([3.0, 2.8, 2.5, 2.6]):
            m.propose(node(f"arm{i}", roofline_ceiling_x=c))
        self.assertGreaterEqual(len({m.thompson_pick(seed=s) for s in range(60)}), 2)
        self.assertEqual(m.thompson_pick(seed=5), m.thompson_pick(seed=5))
        rows = m.rank(draws=4000, seed=1)
        self.assertAlmostEqual(sum(r["ts_share"] for r in rows), 1.0)
        self.assertLess(max(r["ts_share"] for r in rows), 0.99)

    def test_target_filter_and_transfer(self):
        m = fresh()
        m.propose(node("cloud-only", hardware_target="cloud-gpu"))
        m.propose(node("cloud-weights", hardware_target="cloud-gpu", transfer_targets={"edge-box": 0.9}))
        ids = [r["id"] for r in m.rank(target="edge")]
        self.assertNotIn("cloud-only", ids)
        self.assertIn("cloud-weights", ids)

    def test_budget_respected(self):
        m = fresh()
        for i in range(5):
            m.propose(node(f"c{i}", hardware_target="cloud-gpu", cost_usd_est=30.0))
        rows = m.rank(budget_usd=60.0)
        self.assertLessEqual(sum(r["cost_usd"] for r in rows if r["funded"]), 60.0)
        self.assertEqual(sum(r["funded"] for r in rows), 2)

    def test_bad_inputs_raise_at_the_boundary(self):
        with self.assertRaises(ValueError):
            node("x", status="NOPE")
        with self.assertRaises(ValueError):
            MetaAllocator.from_config({"nodes": [{"id": "x", "bogus": 1}]})
        with self.assertRaises(ValueError):
            MetaAllocator.from_config({"nodes": [{"id": "x", "lane": "a"}]})   # missing required fields


class Graveyard(unittest.TestCase):
    def test_graveyard_dedupe_and_logged_reproposal(self):
        m = fresh()
        m.propose(node("dead"))
        m.ingest(rec("r", "dead", speedup_ratio=3, quality_candidate=0.2))
        self.assertFalse(m.propose(node("dead-v2", mechanism_family="dead")))
        self.assertNotIn("dead-v2", m.nodes)
        self.assertTrue(m.propose(node("dead-v3", mechanism_family="dead"),
                                  falsifier_breaking_change="new tokenizer-aligned projector"))
        self.assertEqual(m.graveyard["dead"]["reproposals"][0]["new_id"], "dead-v3")
        self.assertIn("dead", m.nodes["dead-v3"].parent_ids)
        self.assertIn("dead-v3", [r["id"] for r in m.rank()])

    def test_child_of_killed_parent_is_blocked(self):
        m = fresh()
        m.propose(node("p"))
        m.propose(node("child", parent_ids=["p"]))
        m.ingest(rec("r", "p", speedup_ratio=3, quality_candidate=0.2))
        self.assertNotIn("child", [r["id"] for r in m.rank()])
        self.assertEqual(m.nodes["child"].status, "CENSORED_BLOCKED")

    def test_signature_only_graveyard_blocks_reproposal(self):
        m = fresh()
        m.bury_signature("old", "lane-a", "fam", "edge-box", "MEASURED_NULL", "0/100")
        self.assertFalse(m.propose(node("new", mechanism_family="fam")))
        with self.assertRaises(ValueError):
            m.bury_signature("z", "l", "f", "h", "NOT_A_STATE", "x")

    def test_graveyard_states(self):
        m = fresh()
        for nid, reason, state in (("a", "QUALITY_FAIL: x", "QUALITY_FAIL"), ("b", "PHYSICAL bound", "PHYSICAL_BOUND"),
                                   ("c", "COUNCIL_STOP", "POLICY_STOP"), ("d", "INFRA", "CENSORED"),
                                   ("e", "nothing", "MEASURED_NULL")):
            m.propose(node(nid, status="FALSIFIED_KILL", graveyard_reason=reason))
            self.assertEqual(m.graveyard[nid]["state"], state)
        self.assertTrue({g["state"] for g in m.graveyard.values()} <= set(ma.GRAVE_STATES))


class Council(unittest.TestCase):
    def test_stall_trigger_after_three_nonkeeps(self):
        m = fresh()
        m.propose(node("s", quality_floor=0.0))
        for i in range(2):
            m.ingest(rec(f"r{i}", "s", speedup_ratio=1.01, baseline_aa_noise_pct=5))
        self.assertFalse(m.due_council_check()["due"])
        m.ingest(rec("r2", "s", speedup_ratio=1.01, baseline_aa_noise_pct=5))
        due = m.due_council_check()
        self.assertTrue(due["due"])
        self.assertIn("consecutive non-keeps", due["reasons"][0])
        m.mark_council_done("ran")
        self.assertFalse(m.due_council_check()["due"])

    def test_three_strike_escalation(self):
        m = fresh()
        m.propose(gnode("s", quality_floor=0.0))
        steps = []
        for k in range(3):
            for i in range(3):
                m.ingest(rec(f"s{k}{i}", "s", speedup_ratio=1.0, baseline_aa_noise_pct=1.0))
            self.assertEqual(m.nodes["s"].stalls, k + 1)
            self.assertEqual(m.gate(m.nodes["s"]), "STALL_HOLD")
            _, brief, _ = m.tick(dry_run=True, today=D_BEFORE)
            steps.append(next(s for s in ("COUNCIL_REVIEW", "FRESH_PROFILING", "RETARGET_OR_RECORD_MEASURED_NULL")
                              if s in brief))
            m.meta.setdefault("stalls_reviewed", {})["s"] = m.nodes["s"].stalls    # council reviewed it
            self.assertEqual(m.gate(m.nodes["s"]), "ELIGIBLE")
        self.assertEqual(steps, ["COUNCIL_REVIEW", "FRESH_PROFILING", "RETARGET_OR_RECORD_MEASURED_NULL"])

    def test_every_ten_experiments(self):
        m = fresh()
        m.propose(node("k", quality_floor=0.0, roofline_ceiling_x=100.0))
        for i in range(9):
            m.ingest(rec(f"r{i}", "k", speedup_ratio=1.06 if i % 2 else 1.0, baseline_aa_noise_pct=29.5))
        self.assertFalse(m.due_council_check()["due"])
        m.ingest(rec("r9", "k", speedup_ratio=1.06, baseline_aa_noise_pct=29.5))
        self.assertTrue(any("experiments since" in r for r in m.due_council_check()["reasons"]))

    def test_brief_lists_graveyard_and_configurable_seats(self):
        m = fresh()
        m.propose(node("g", status="FALSIFIED_KILL", graveyard_reason="MEASURED_REGRESSION"))
        m.meta["council_seats"] = ["Seat-Zeta: reprice top 5"]
        txt = m.council_brief()
        self.assertIn("Seat-Zeta", txt)
        self.assertIn("`g`", txt)


def gnode(nid, **kw):
    base = dict(decision_changed="ship it", threshold=">= 1.2x", noise_pct=2.0, wall_hours_est=0.5)
    base.update(kw)
    return node(nid, **base)


class Allocation(unittest.TestCase):
    def test_shadow_pricing_flips_at_cutoff(self):
        m = fresh()
        n = gnode("g", hardware_target="cloud-gpu", cost_usd_est=100.0, wall_hours_est=0.0)
        m.propose(n)
        self.assertAlmostEqual(m.cost_effective(n, D_BEFORE), 2.0)
        self.assertAlmostEqual(m.cost_effective(n, D_AFTER), 100.0)

    def test_cost_prices_verify_attention_and_hours(self):
        m = fresh()
        a = gnode("a", hardware_target="cloud-gpu", wall_hours_est=0.0, attention_hours=0.1)
        b = gnode("b", hardware_target="cloud-gpu", wall_hours_est=0.0, verify_hours=1.0, attention_hours=1.0)
        c = gnode("c", wall_hours_est=2.0)
        for x in (a, b, c):
            m.propose(x)
        self.assertAlmostEqual(m.cost_effective(b, D_BEFORE) - m.cost_effective(a, D_BEFORE),
                               PRICING.verify_hour_usd + 0.9 * ma.LAMBDA_ATTENTION, places=6)
        self.assertAlmostEqual(m.cost_effective(c, D_BEFORE), 2.0 * 4.0, places=6)

    def test_needs_runner_and_no_decision(self):
        m = fresh()
        m.propose(gnode("r", has_runner=False))
        m.propose(node("d"))
        self.assertEqual(m.gate(m.nodes["r"]), "NEEDS_RUNNER")
        self.assertEqual(m.gate(m.nodes["d"]), "NO_DECISION")
        al = m.allocate(D_BEFORE)
        self.assertNotIn("r", [x["id"] for x in al["dispatch"]])
        self.assertIn("r", al["buckets"]["NEEDS_RUNNER"])

    def test_wip_cap_and_mandatory_first(self):
        m = fresh()
        for i in range(6):
            m.propose(gnode(f"n{i}", roofline_ceiling_x=4.0 + i))
        m.propose(gnode("must", node_kind="measurement", mandatory=True, wall_hours_est=50.0))
        al = m.allocate(D_BEFORE)
        self.assertLessEqual(len(al["dispatch"]), ma.MAX_ACTIVE)
        self.assertEqual(al["dispatch"][0]["id"], "must")
        for r in al["dispatch"][1:3]:
            m.nodes[r["id"]].active = True
        self.assertEqual(len(m.allocate(D_BEFORE)["dispatch"]), 1)       # 2 active -> 1 slot
        self.assertEqual(len(m.allocate(D_BEFORE, max_active=1)["dispatch"]), 0)   # explicit cap

    def test_do_nothing_when_net_nonpositive(self):
        m = fresh()
        m.propose(gnode("pricey", wall_hours_est=10000.0))
        al = m.allocate(D_BEFORE)
        self.assertEqual(al["dispatch"], [])
        self.assertIn("pricey", al["idle"])

    def test_owner_block_spend_auth_and_quota(self):
        m = fresh()
        m.register_hardware("cloud-h", "cloud", quota=0)
        m.propose(gnode("own", owner_block="owner says no"))
        m.propose(gnode("spend", hardware_target="cloud-gpu", cost_usd_est=5.0))
        m.propose(gnode("q", hardware_target="cloud-h"))
        self.assertEqual(m.gate(m.nodes["own"]), "OWNER_BLOCKED")
        self.assertEqual(m.gate(m.nodes["spend"]), "NEEDS_SPEND_AUTH")
        self.assertEqual(m.gate(m.nodes["spend"], authorized_usd=10.0), "ELIGIBLE")
        self.assertEqual(m.gate(m.nodes["q"], authorized_usd=10.0), "QUOTA_BLOCKED")

    def test_dedupe(self):
        m = fresh()
        m.propose(gnode("x1", dedupe_key="same"))
        m.propose(gnode("x2", mechanism_family="other", dedupe_key="same"))
        al = m.allocate(D_BEFORE)
        self.assertEqual(len([r for r in al["dispatch"] if r["id"] in ("x1", "x2")]), 1)
        self.assertEqual(len(al["duplicates"]), 1)

    def test_aa_gate_unlocked_by_measurement_node(self):
        m = fresh()
        m.propose(gnode("noisy", noise_pct=5.0))
        self.assertEqual(m.gate(m.nodes["noisy"]), "AA_GATED")
        m.meta["aa_gate_passed"] = True
        self.assertEqual(m.gate(m.nodes["noisy"]), "ELIGIBLE")
        m2 = fresh()
        m2.propose(gnode("aa", node_kind="measurement", noise_pct=3.0))
        m2.propose(gnode("noisy", noise_pct=5.0))
        m2.meta["aa_node"] = "aa"
        self.assertEqual(m2.gate(m2.nodes["noisy"]), "AA_GATED")
        m2.nodes["aa"].status = "PROMOTE"
        self.assertEqual(m2.gate(m2.nodes["noisy"]), "ELIGIBLE")

    def test_evsi_nonnegative(self):
        for mu in (-1.0, -0.1, 0.0, 0.05, 0.5, 2.0):
            for var in (1e-4, 0.01, 1.0):
                for sig2 in (1e-4, 0.01, 1.0):
                    self.assertGreaterEqual(ma.evsi_normal(mu, var, sig2), -1e-12)

    def test_thompson_arm_only_on_dispatch(self):
        m = fresh()
        m.propose(gnode("armed", arms=["a", "b", "c"]))
        m.propose(gnode("held", arms=["a", "b"], has_runner=False))
        a1, a2 = m.allocate(D_BEFORE, seed=3), m.allocate(D_BEFORE, seed=3)
        self.assertEqual(a1["dispatch"][0]["arm"], a2["dispatch"][0]["arm"])
        self.assertIn(a1["dispatch"][0]["arm"], ["a", "b", "c"])
        self.assertNotIn("held", [r["id"] for r in a1["dispatch"]])

    def test_tick_dry_run_does_not_mutate(self):
        m = fresh()
        m.propose(gnode("a"))
        m.propose(gnode("b", has_runner=False))
        before = m.to_json()
        text, _, al = m.tick(dry_run=True, today=D_BEFORE)
        self.assertEqual(m.to_json(), before)
        self.assertIn("DISPATCH", text)
        self.assertIn("NEEDS_RUNNER", text)
        m.tick(dry_run=False, today=D_BEFORE)
        self.assertTrue(all(m.nodes[r["id"]].active for r in al["dispatch"]))

    def test_criticality_gate_all_four(self):
        m = fresh()
        m.propose(node("crit", quality_floor=0.0))
        for i, sc in enumerate([1, 2, 4, 1, 2, 4]):
            m.ingest(rec(f"r{i}", "crit", speedup_ratio=1.5, baseline_aa_noise_pct=1.0, wall_sec=600,
                         extra={"scale": sc, "throughput": 10 * sc ** 0.8}))
            if m.nodes["crit"].status == "PROMOTE":
                break
        g = m.criticality_gate(m.nodes["crit"])
        self.assertTrue(all(g["gates"].values()), g)
        self.assertAlmostEqual(g["alpha_hat"], 0.8, places=6)

    def test_core_has_no_domain_seeds(self):
        self.assertFalse(hasattr(ma, "seed_from_workspace"))
        self.assertEqual(MetaAllocator().hardware, {})
        self.assertEqual(MetaAllocator().nodes, {})


EXAMPLE = ROOT / "examples" / "meta_allocator_hills.json"


class ConfigAndCli(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(argv))
        return code, buf.getvalue()

    def test_roundtrip(self):
        m = MetaAllocator.from_config(json.loads(EXAMPLE.read_text()))
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "s.json")
            m.save(p)
            self.assertEqual(m.to_json(), MetaAllocator.load(p).to_json())

    def test_example_spans_all_hills_and_allocates(self):
        m = MetaAllocator.from_config(json.loads(EXAMPLE.read_text()))
        lanes = set(m.lanes)
        for hill in ("llm-inference", "creative-waves", "vasko-sft", "cairn-engine", "z0intelligence"):
            self.assertIn(hill, lanes)
        al = m.allocate(D_BEFORE)
        self.assertGreaterEqual(len(al["dispatch"]), 1)
        self.assertLessEqual(len(al["dispatch"]), ma.MAX_ACTIVE)
        self.assertTrue({r["id"] for r in al["dispatch"]}.isdisjoint(m.graveyard))

    def test_cli_rank_ingest_audit(self):
        with tempfile.TemporaryDirectory() as d:
            st, jl = str(Path(d) / "s.json"), Path(d) / "r.jsonl"
            code, out = self.run_cli("meta-rank", "--problem", str(EXAMPLE), "--state", st, "--json", "--draws", "200")
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["ranking"])
            nid = next(iter(json.loads(EXAMPLE.read_text())["nodes"]))["id"]
            jl.write_text(json.dumps({"receipt_id": "x1", "node_id": nid, "speedup_ratio": 1.3,
                                      "baseline_aa_noise_pct": 5, "verified": True, "unknown_field": 7}) + "\n")
            code, out = self.run_cli("meta-ingest", "--state", st, str(jl))
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["counts"], {"UPDATED": 1})
            code, out = self.run_cli("meta-audit", "--state", st, "--trials", "1000")
            self.assertEqual(code, 0)
            self.assertIn("PASS", out)

    def test_cli_requires_state_or_problem(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_cli("meta-rank", "--state", str(Path(d) / "none.json"))[0], 2)


if __name__ == "__main__":
    unittest.main()
