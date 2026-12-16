from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from evolution_lab.models import extract_features, fit_student, softmax_predict
from evolution_lab.schema import Architecture, Curriculum, ExperimentGenome, GenomeError
from evolution_lab.task import Episode, apply_strobe, build_task


def _ep(T: int = 8, F: int = 3) -> Episode:
    return Episode(np.ones((T, F)), np.zeros(T, dtype=np.int64), env="iid")


def _genome(family: str, **cur) -> ExperimentGenome:
    return ExperimentGenome(
        id=f"strobe-{family}",
        lineage="strobe",
        hypothesis="train with glasses on, evaluate with glasses off",
        architecture=Architecture(family=family, hidden=32, history=8),
        curriculum=Curriculum(delayed_cue=True, **cur),
    )


class ApplyStrobeTests(unittest.TestCase):
    def test_iid_default_matches_legacy_stream(self):
        ep = _ep(T=8)
        got = apply_strobe(ep, 0.5, np.random.default_rng(3))
        rng = np.random.default_rng(3)
        want = ep.frames.copy()
        for t in range(7):
            if rng.random() < 0.5:
                want[t] = 0.0
        np.testing.assert_array_equal(got.frames, want)
        self.assertTrue(np.all(got.frames[-1] == 1.0))

    def test_include_last_can_occlude_current_frame(self):
        hits = 0
        for s in range(64):
            out = apply_strobe(_ep(), 0.5, np.random.default_rng(s), mode="periodic", include_last=True)
            hits += int(np.all(out.frames[-1] == 0.0))
        self.assertGreater(hits, 0)

    def test_periodic_closes_exact_duty_fraction(self):
        for drop, closed in ((0.25, 2), (0.5, 4), (0.75, 6)):
            for s in range(8):
                out = apply_strobe(_ep(T=8), drop, np.random.default_rng(s), mode="periodic", include_last=True)
                self.assertEqual(int((out.frames.sum(axis=1) == 0).sum()), closed)

    def test_periodic_closed_frames_are_one_block_per_period(self):
        out = apply_strobe(_ep(T=8), 0.5, np.random.default_rng(0), mode="periodic", include_last=True, period=4)
        closed = (out.frames.sum(axis=1) == 0).astype(int)
        for k in range(4):
            self.assertEqual(closed[k], closed[k + 4])

    def test_zero_drop_is_identity(self):
        ep = _ep()
        self.assertIs(apply_strobe(ep, 0.0, np.random.default_rng(0), mode="periodic", include_last=True), ep)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            apply_strobe(_ep(), 0.5, np.random.default_rng(0), mode="sine")

    def test_genome_rejects_unknown_mode(self):
        g = _genome("gru", strobe_mode="sine")
        with self.assertRaises(GenomeError):
            g.validate()


class GlassesOffEvalTests(unittest.TestCase):
    def setUp(self):
        self.base = _genome("gru", strobe_drop=0.75, strobe_mode="periodic", strobe_include_last=True)
        self.data = build_task(self.base, n_train=96, n_val=24, n_confirm=24, n_ood=16)

    def test_predict_is_glasses_off_by_default(self):
        student = fit_student(self.base, self.data.train)
        eps = self.data.confirm
        X, _, _ = extract_features(self.base, eps, np.random.default_rng(0), weights=student.extras, strobe=False)
        want = softmax_predict(X, student.extras["W"]).argmax(axis=1)
        np.testing.assert_array_equal(student.predict_fn(eps), want)

    def test_eval_strobe_is_diagnostic_glasses_on(self):
        g_on = replace(self.base, curriculum=replace(self.base.curriculum, eval_strobe=True))
        off = fit_student(self.base, self.data.train).predict_fn(self.data.confirm + self.data.ood)
        on = fit_student(g_on, self.data.train).predict_fn(self.data.confirm + self.data.ood)
        self.assertFalse(np.array_equal(off, on))

    def test_model_init_is_shared_across_strobe_arms(self):
        cont = replace(self.base, curriculum=replace(self.base.curriculum, strobe_drop=0.0))
        a = fit_student(cont, self.data.train).extras
        b = fit_student(self.base, self.data.train).extras
        for k in ("Wz", "Uz", "Wh", "Uh"):
            np.testing.assert_array_equal(a[k], b[k])

    def test_local_plasticity_eval_ignores_training_strobe(self):
        g = _genome("local_plasticity", strobe_drop=0.75, strobe_mode="periodic", strobe_include_last=True)
        g = replace(g, training=replace(g.training, plasticity_epochs=2))
        student = fit_student(g, self.data.train)
        g_on = replace(g, curriculum=replace(g.curriculum, eval_strobe=True))
        from evolution_lab.models import _local_plasticity_predict_fn

        ex = student.extras
        on = _local_plasticity_predict_fn(g_on, W_pn_kc=ex["W_pn_kc"], k_winners=ex["k_winners"], W=ex["W_kc_mbon"])
        clean = _local_plasticity_predict_fn(
            replace(g, curriculum=replace(g.curriculum, strobe_drop=0.0)),
            W_pn_kc=ex["W_pn_kc"],
            k_winners=ex["k_winners"],
            W=ex["W_kc_mbon"],
        )
        eps = self.data.confirm + self.data.ood
        np.testing.assert_array_equal(student.predict_fn(eps), clean(eps))
        self.assertFalse(np.array_equal(student.predict_fn(eps), on(eps)))


if __name__ == "__main__":
    unittest.main()
