"""Re-judge every OOD-gate citation on p0 vs the rebuilt p1 ood split.

Usage: python3 scripts/rejudge_ood_epoch.py [out.json]

For each policy that earned an "ood >= 0.85" pass on p0 (committed student bundle,
teacher rule, train-majority, best constant) report its ood accuracy on p0 and p1,
the best-constant floor on each split, and whether the gate is meaningful:
  verdict = MEANINGFUL  if floor < 0.85 and policy > floor and policy >= 0.85
            FAILS_ON_P1 if floor < 0.85 and policy < 0.85 (or <= floor)
            VOID_ON_P0  if floor >= 0.85 (a constant policy passes; nothing certified)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evolution_lab.l2_benchmark import _load_student, _majority_predict, _rule_predict  # noqa: E402
from evolution_lab.splits import (  # noqa: E402
    best_constant_score,
    default_splits_dir,
    epoch_splits_dir,
    load_splits,
    scored_label_hist,
)

GATE = 0.85


def _acc(pred, eps) -> float:
    y = np.stack([ep.labels[-1] for ep in eps])
    return float((np.asarray(pred) == y).mean())


def _verdict(floor: float, score: float) -> str:
    if floor >= GATE:
        return "VOID_ON_P0"
    if score > floor and score >= GATE:
        return "MEANINGFUL"
    return "FAILS_ON_P1"


def main() -> int:
    p0 = load_splits(default_splits_dir())
    p1 = load_splits(epoch_splits_dir("p1"))
    out: dict = {"gate": GATE, "epochs": {}, "policies": {}}
    for name, d in (("p0", p0), ("p1", p1)):
        out["epochs"][name] = {
            "ood_n": len(d.ood),
            "ood_scored_label_hist": {str(k): v for k, v in scored_label_hist(d.ood).items()},
            "best_constant_score": best_constant_score(d.ood),
        }
    genome, student = _load_student()
    policies = {
        "recovery_student (data/p0/recovery_student.npz)": lambda d: student.predict_fn(d.ood),
        "teacher_rule": lambda d: _rule_predict(d.ood),
        "train_majority": lambda d: _majority_predict(d.train, d.ood),
    }
    for pname, fn in policies.items():
        row = {}
        for ename, d in (("p0", p0), ("p1", p1)):
            floor = best_constant_score(d.ood)
            score = _acc(fn(d), d.ood)
            row[ename] = {"ood": score, "best_constant": floor, "verdict": _verdict(floor, score)}
        out["policies"][pname] = row
    text = json.dumps(out, indent=2) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
