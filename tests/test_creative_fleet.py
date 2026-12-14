from __future__ import annotations

import unittest

from evolution_lab import creative_fleet as cf


class CreativeFleetTests(unittest.TestCase):
    def test_zones_fence_us_central1_and_order(self):
        self.assertFalse(any(z.startswith("us-central1") for z in cf.L4_ZONES))
        regions = [z.rsplit("-", 1)[0] for z in cf.L4_ZONES]
        self.assertEqual(list(dict.fromkeys(regions)), ["us-east1", "us-west4", "us-west1"])

    def test_create_cmd_invariants(self):
        p = cf.make_plan("canary-x")
        cmd = " ".join(cf.build_create_cmd(p, "us-east1-b", "s.sh"))
        for need in ("creative-c-canary-x", "--provisioning-model=SPOT", "--instance-termination-action=DELETE",
                     "--boot-disk-type=pd-balanced", "project=creative-waves", "--max-run-duration=900s"):
            self.assertIn(need, cmd)
        with self.assertRaises(AssertionError):
            cf.build_create_cmd(p, "us-central1-a", "s.sh")

    def test_spend_guard(self):
        p = cf.make_plan("t")
        self.assertLess(cf.spend_guard(p, 2, 0.50), 0.50)
        with self.assertRaises(SystemExit):
            cf.spend_guard(p, 2, 0.05)

    def test_scratch_under_phase0(self):
        self.assertTrue(cf.make_plan("t").ckpt_uri.startswith("gs://kraj-gpu-credits-phase0/creative-waves/"))


if __name__ == "__main__":
    unittest.main()
