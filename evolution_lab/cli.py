"""CLI: seed, run, evolve, dashboard, lock-splits, receipt."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys
import numpy as np

from .archive import Archive
from .dashboard import write_dashboard
from .elites import MapElites
from .engine import run_one, seed_genomes, summarize
from .gym import make_env, rollout_teacher
from .mutate import crossover, mutate
from .schema import ExperimentGenome, genome_from_dict, load_genome


def default_run_dir(root: Path) -> Path:
    return root / "runs" / "p0"


def _root_from_here() -> Path:
    return Path(__file__).resolve().parents[1]


def cmd_seed(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    gdir = run_dir / "genomes"
    gdir.mkdir(parents=True, exist_ok=True)
    for g in seed_genomes():
        (gdir / f"{g.id}.json").write_text(json.dumps(g.to_dict(), indent=2) + "\n")
    print(f"wrote {len(list(gdir.glob('*.json')))} genomes to {gdir}")


def _load_all(run_dir: Path) -> list[ExperimentGenome]:
    gdir = run_dir / "genomes"
    files = sorted(gdir.glob("*.json"))
    if not files:
        return seed_genomes()
    return [load_genome(p) for p in files]


def cmd_run(run_dir: Path, level: int) -> None:
    archive = Archive(run_dir / "archive.jsonl")
    elites = MapElites()
    prior = archive.read()
    for g in _load_all(run_dir):
        rec = run_one(g, archive, elites, level=level, prior=prior)
        prior.append(rec)
        print(f"{rec['status']:7} {g.id:28} success={rec.get('metrics', {}).get('success_rate', '—')} ΔHV={rec.get('delta_hv', 0):.5f}")
    stats = summarize(archive.read())
    print(json.dumps(stats, indent=2))
    write_dashboard(archive.read(), run_dir / "dashboard.html")
    print(f"dashboard {run_dir / 'dashboard.html'}")


def cmd_evolve(run_dir: Path, generations: int, level: int, n_children: int) -> None:
    archive = Archive(run_dir / "archive.jsonl")
    elites = MapElites()
    prior = archive.read()
    population = _load_all(run_dir)
    rng = np.random.default_rng(42)
    for gen in range(generations):
        ok_ids = {r["experiment_id"] for r in prior if r.get("status") == "ok"}
        parents = [g for g in population if g.id in ok_ids] or population
        children = []
        for i in range(n_children):
            p = parents[int(rng.integers(0, len(parents)))]
            if len(parents) > 1 and rng.random() < 0.25:
                q = parents[int(rng.integers(0, len(parents)))]
                child = crossover(p, q, rng, generation=gen + 1)
            else:
                child = mutate(p, rng, generation=gen + 1)
            children.append(child)
            rec = run_one(child, archive, elites, level=level, prior=prior)
            prior.append(rec)
            population.append(child)
            print(f"g{gen+1} {rec['status']:7} {child.id:36} {rec.get('metrics', {}).get('success_rate', '—')}")
        (run_dir / "genomes").mkdir(parents=True, exist_ok=True)
        for c in children:
            (run_dir / "genomes" / f"{c.id}.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
    write_dashboard(archive.read(), run_dir / "dashboard.html")
    print(json.dumps(summarize(archive.read()), indent=2))


def cmd_gym_smoke(n: int, delayed_cue: bool) -> None:
    """Closed-loop teacher on the P0 gym. Not FlyGym, not OpenEvolve."""
    env = make_env("hermes_recovery", delayed_cue=delayed_cue)
    rewards = []
    for seed in range(n):
        _ep, mean = rollout_teacher(env, seed=seed)
        rewards.append(mean)
    report = {
        "env": "hermes_recovery",
        "n": n,
        "teacher_mean_reward": float(np.mean(rewards)),
        "teacher_perfect": all(r == 1.0 for r in rewards),
        "note": "FlyGym/OpenEvolve are not this env; make_env refuses those names.",
    }
    print(json.dumps(report, indent=2))
    if not report["teacher_perfect"]:
        raise SystemExit(1)


def cmd_lock_splits(data_dir: Path) -> None:
    from .splits import lock_splits

    dest = lock_splits(data_dir)
    print(f"locked splits {dest}")


def cmd_receipt(*, issue: str) -> None:
    from .receipt import receipt_yaml

    print(receipt_yaml(issue=issue), end="")


def cmd_quest_falsification(run_dir: Path, level: int) -> None:
    """Does the best reservoir still beat a refit rewired graph?"""
    from .schema import Architecture, Training

    archive = Archive(run_dir / "archive.jsonl")
    elites = MapElites()
    prior = archive.read()
    best = None
    best_s = -1.0
    for r in prior:
        if r.get("status") != "ok":
            continue
        fam = (r.get("genome") or {}).get("architecture", {}).get("family")
        if fam not in {"fixed_reservoir", "fly_connectome"}:
            continue
        s = float((r.get("metrics") or {}).get("success_rate") or 0)
        if s > best_s:
            best_s, best = s, r
    if best is None:
        print("no reservoir champion yet; run `run` first")
        return
    champ = genome_from_dict(best["genome"])
    ctrl = ExperimentGenome(
        id=f"falsify-rewire-{champ.id}",
        lineage="falsification",
        hypothesis=f"Degree-style rewire of {champ.id} with refit readout.",
        parents=(champ.id,),
        role="skeptic",
        architecture=Architecture(
            family="rewired_reservoir",
            hidden=champ.architecture.hidden,
            history=champ.architecture.history,
            sparsity=champ.architecture.sparsity,
        ),
        training=Training(seed=champ.training.seed + 123),
        curriculum=champ.curriculum,
    )
    rec = run_one(ctrl, archive, elites, level=level, prior=prior)
    print(json.dumps({"champion": champ.id, "champion_success": best_s, "rewire": rec["metrics"]}, indent=2))
    write_dashboard(archive.read(), run_dir / "dashboard.html")


def cmd_receipt_v2_verify(path: Path) -> int:
    """Exit 1 on any hash mismatch, unverified row or an empty file (fail closed)."""
    from .receipt_v2 import verify_file

    res = verify_file(str(path))
    print(json.dumps(res, sort_keys=True))
    return 0 if res["rows"] > 0 and res["rows"] == res["verified_ok"] else 1


def cmd_meta(args: argparse.Namespace, default_state: Path) -> int:
    from .meta_allocator import MetaAllocator, audit
    from .receipt_v2 import ReceiptV2

    state = args.state or default_state
    m = None
    seeded = False
    try:
        if state.exists():
            m = MetaAllocator.load(str(state))
        elif getattr(args, "problem", None):
            m = MetaAllocator.from_config(json.loads(args.problem.read_text(encoding="utf-8")))
            seeded = True
    except (OSError, ValueError) as e:
        print(f"meta: {e}", file=sys.stderr)
        return 2
    if args.cmd == "meta-audit":
        lines, ok = audit(m, args.trials)
        print("\n".join(lines))
        return 0 if ok else 1
    if m is None:
        print(f"no state at {state}; pass --problem <config.json> to meta-rank first", file=sys.stderr)
        return 2
    if args.cmd == "meta-ingest":
        counts: dict[str, int] = {}
        for line in args.jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                res = m.ingest(ReceiptV2.from_dict(json.loads(line)))
            except (TypeError, ValueError):
                res = "REJECTED_MALFORMED"
            counts[res] = counts.get(res, 0) + 1
        m.save(str(state))
        print(json.dumps({"counts": counts, "council": m.due_council_check()}, sort_keys=True))
        return 0
    rows = m.rank(budget_usd=args.budget_usd, target=args.target, draws=args.draws, seed=args.seed)
    al = m.allocate(target=args.target, seed=args.seed)
    m.save(str(state))
    if args.json:
        print(json.dumps({"ranking": rows, "dispatch": al["dispatch"], "buckets": al["buckets"]}, default=str))
        return 0
    print(f"target={args.target} budget=${args.budget_usd:.2f} eligible={len(rows)}" + (" (state seeded)" if seeded else ""))
    for i, r in enumerate(rows, 1):
        print(f"{i:2d} {r['id']:32s} {r['hw']:12s} ts={r['ts_share']:.3f} abab={r['abab']:.4f} {r['grade']} "
              f"cost=${r['cost']:.2f} {'funded' if r['funded'] else '-'}")
    for i, r in enumerate(al["dispatch"], 1):
        print(f"  dispatch {i}. {r['id']} value=${r['value']:.1f} cost=${r['cost']:.2f}"
              + (f" arm={r['arm']}" if r.get("arm") else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    root = _root_from_here()
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--run-dir", type=Path, default=default_run_dir(root))
    p = argparse.ArgumentParser(prog="evolution_lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed", parents=[parent])
    pr = sub.add_parser("run", parents=[parent])
    pr.add_argument("--level", type=int, default=1)
    pe = sub.add_parser("evolve", parents=[parent])
    pe.add_argument("--generations", type=int, default=2)
    pe.add_argument("--level", type=int, default=1)
    pe.add_argument("--children", type=int, default=4)
    pq = sub.add_parser("quest", parents=[parent])
    pq.add_argument("name", choices=["falsification"])
    pq.add_argument("--level", type=int, default=1)
    sub.add_parser("dashboard", parents=[parent])
    pg = sub.add_parser("gym-smoke", parents=[parent])
    pg.add_argument("--n", type=int, default=24)
    pg.add_argument("--no-delayed-cue", action="store_true")
    pl = sub.add_parser("lock-splits", parents=[parent])
    pl.add_argument("--data-dir", type=Path, default=None)
    prc = sub.add_parser("receipt", parents=[parent])
    prc.add_argument("--issue", default="2")
    pv = sub.add_parser("receipt-v2-verify", parents=[parent])
    pv.add_argument("jsonl", type=Path)
    pmr = sub.add_parser("meta-rank", parents=[parent])
    pmr.add_argument("--problem", type=Path, default=None, help="problem config JSON; seeds --state when absent")
    pmr.add_argument("--state", type=Path, default=None)
    pmr.add_argument("--budget-usd", type=float, default=60.0)
    pmr.add_argument("--target", default="all", help="platform name or 'all'")
    pmr.add_argument("--draws", type=int, default=2000)
    pmr.add_argument("--seed", type=int, default=0)
    pmr.add_argument("--json", action="store_true")
    pmi = sub.add_parser("meta-ingest", parents=[parent])
    pmi.add_argument("jsonl", type=Path)
    pmi.add_argument("--state", type=Path, default=None)
    pma = sub.add_parser("meta-audit", parents=[parent])
    pma.add_argument("--state", type=Path, default=None)
    pma.add_argument("--trials", type=int, default=10000)
    args = p.parse_args(argv)
    run_dir = args.run_dir
    if args.cmd == "seed":
        cmd_seed(run_dir)
    elif args.cmd == "run":
        cmd_run(run_dir, args.level)
    elif args.cmd == "evolve":
        cmd_evolve(run_dir, args.generations, args.level, args.children)
    elif args.cmd == "quest":
        cmd_quest_falsification(run_dir, args.level)
    elif args.cmd == "dashboard":
        archive = Archive(run_dir / "archive.jsonl")
        dest = write_dashboard(archive.read(), run_dir / "dashboard.html")
        print(dest)
    elif args.cmd == "gym-smoke":
        cmd_gym_smoke(args.n, delayed_cue=not args.no_delayed_cue)
    elif args.cmd == "lock-splits":
        data_dir = args.data_dir or (root / "data" / "p0")
        cmd_lock_splits(data_dir)
    elif args.cmd == "receipt":
        cmd_receipt(issue=args.issue)
    elif args.cmd == "receipt-v2-verify":
        return cmd_receipt_v2_verify(args.jsonl)
    elif args.cmd in ("meta-rank", "meta-ingest", "meta-audit"):
        return cmd_meta(args, run_dir / "meta_allocator_state.json")
    return 0
