# OOD epoch p1 (replaces the single-class p0 ood split for gating)

**Defect.** `data/p0/ood.npz` has n=32 and the scored label (`labels[:, -1]`) is `{2: 32}`.
`make_episode(ood=True)` always built kind 5 (hard+unfamiliar), whose teacher label is always
`escalate`. A constant "escalate" policy scored ood=1.000 against the `ood >= 0.85` gate in
`select.py` / `gpu_evolve.py` / `l2_benchmark.py`, so the gate certified nothing.

**Fix (new epoch, p0 untouched).**
- `data/p1/`: train/val/confirm are byte-identical to p0; only `ood` is rebuilt (n=48, seed
  20261213, stratified over unseen failure kinds 5/6/7 -> escalate / restart_sandbox / page_human).
  Scored-label histogram `{1: 8, 2: 30, 4: 10}`; best constant policy = 0.625; the first-32 slice
  that `bench` uses is also 0.625.
- `check_gates` now also requires: `ood_best_constant` present (fail closed), `< ood_max_constant`
  (0.85), and `ood_success > ood_best_constant`. Same check in `gpu_evolve.cpu_rebench_top` and the
  `l2_benchmark` gates (`ood_split_nontrivial`, `ood_beats_constant`).
- `splits.load_gate_splits()` scores gates on p1 when present; `load_splits()` still returns p0.

**Re-judge** (`python3 scripts/rejudge_ood_epoch.py`; output in `results/ood-epoch-p1-rejudge.json`):

| policy | p0 ood (floor 1.000) | p1 ood (floor 0.625) | verdict |
|---|---|---|---|
| committed recovery student (`data/p0/recovery_student.npz`) | 1.000 | 1.000 | p0 pass VOID; p1 pass MEANINGFUL |
| teacher rule on last frame (control) | 1.000 | 0.708 | p0 VOID; fails 0.85 on p1 (cannot see the delayed cue) |
| train-majority (control) | 1.000 | 0.625 | p0 VOID; fails on p1 |
