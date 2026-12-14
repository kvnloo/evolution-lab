import dataclasses
import unittest

from evolution_lab import kerdoios_shadow as K
from evolution_lab.receipt_v2 import verify_row


def unit(uid, prompt, group=None, source="mbpp"):
    return {"uid": uid, "source": source, "prompt": prompt, "visible": None, "group": group or uid,
            "input_sha": K.sha(prompt)}


def meas(uid, f_pass=True, slm_pass=True, slm_vis=True):
    return {"uid": uid, "f_pass": f_pass, "f_cost": 1.0, "f_wall": 1.0, "slm_pass": slm_pass, "slm_vis": slm_vis,
            "slm_cost": 0.01, "slm_wall": 1.0, "ver_cost": 0.001}


class TestRouting(unittest.TestCase):
    def test_near_duplicates_share_a_group_and_split(self):
        ps = ["write a function to add two numbers together please", "write a function to add two numbers together",
              "reverse a linked list in place"]
        raw = [{"uid": f"u{i}", "source": "mbpp", "prompt": p, "visible": None} for i, p in enumerate(ps)]
        us = K.make_units(raw)
        self.assertEqual(us[0]["group"], us[1]["group"])
        self.assertEqual(us[0]["split"], us[1]["split"])
        self.assertNotEqual(us[0]["group"], us[2]["group"])

    def test_escalation_bills_slm_verifier_and_frontier(self):
        r = K.run_arm("B", meas("a", slm_vis=False), 1.0, 1.0, 0.0, 0.5)
        self.assertEqual(r["route"], "slm_escalated")
        self.assertAlmostEqual(r["cost"], 1.0 + 0.01 + 0.001)

    def test_accepted_slm_that_fails_hidden_is_a_critical_drop(self):
        ms = [meas("a", slm_pass=False, slm_vis=True)]
        tot = K.totals(K.replay(ms, [1.0], [1.0], 0.0, 0.5), ms)
        self.assertEqual(tot["B"]["drops"], 1)
        self.assertEqual(tot["A"]["drops"], 0)

    def test_tau_selection_refuses_drops_on_val(self):
        ms = [meas("a", slm_pass=False), meas("b")]
        ts, tb, _ = K.choose_taus(ms, [1.0, 1.0], [0.9, 0.9])
        tot = K.totals(K.replay(ms, [1.0, 1.0], [0.9, 0.9], ts, tb), ms)
        self.assertEqual(tot["B"]["drops"], 0)

    def test_extract_and_sandbox_verdict(self):
        u = {"uid": "m", "source": "mbpp", "prompt": "x", "visible": "assert f(1)==2", "hidden": ["assert f(1)==2", "assert f(2)==3"],
             "test_imports": ""}
        good = "```python\ndef f(x):\n    return x+1\n```"
        bad = "```python\ndef f(x):\n    return 2\n```"
        self.assertTrue(K.hidden_verdict(u, good)[0])
        self.assertTrue(K.visible_verdict(u, bad)[0])      # cheap verifier passes ...
        self.assertFalse(K.hidden_verdict(u, bad)[0])      # ... hidden verdict catches it

    def test_bootstrap_detects_clear_saving(self):
        g = [f"g{i}" for i in range(60)]
        r = K.boot_savings(g, [0.5] * 60, [1.0] * 60, b=200)
        self.assertAlmostEqual(r["point_pct"], 50.0)
        self.assertGreater(r["lo95_pct"], 0)

    def test_promotion_needs_299_independent_offloads(self):
        n = 40
        ms = [meas(f"u{i}") for i in range(n)]
        rows = K.replay(ms, [1.0] * n, [1.0] * n, 0.0, 0.5)
        v = K.verdict(ms, [f"g{i}" for i in range(n)], rows, K.totals(rows, ms))
        self.assertTrue(v["continue_gate"])
        self.assertFalse(v["promotion_denominator_met"])
        self.assertEqual(v["offloads_independent_groups"], n)


class TestBinding(unittest.TestCase):
    def build(self):
        us = [unit("a", "p a"), unit("b", "p b")]
        ms = [meas("a"), meas("b", slm_vis=False)]
        rows = K.replay(ms, [1.0, 1.0], [1.0, 1.0], 0.0, 0.5)
        return K.receipts(us, ms, rows, ["test", "test"], aa_noise_pct=2.0)

    def test_receipts_are_sealed_verified_and_bind(self):
        rs = self.build()
        self.assertEqual(K.bind_check(rs), [])
        for r in rs:
            self.assertTrue(verify_row(dataclasses.asdict(r))[0])

    def test_unbilled_escalation_and_input_mismatch_are_caught(self):
        rs = self.build()
        esc = next(r for r in rs if r.extra["route"] == "slm_escalated")
        esc.extra["costs"]["frontier"] = 0.0
        a = next(r for r in rs if r.extra["arm"] == "A")
        a.extra["input_sha"] = "x"
        bad = " ".join(K.bind_check(rs))
        self.assertIn("escalation_unbilled", bad)
        self.assertIn("input_sha", bad)


if __name__ == "__main__":
    unittest.main()
