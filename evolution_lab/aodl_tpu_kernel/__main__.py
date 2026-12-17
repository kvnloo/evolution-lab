"""CLI for AODL TPU-native searchable policy optimization kernel."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .theory_loop import THEORY_PRESETS, run_theory_loop


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evolution_lab.aodl_tpu_kernel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-theories", help="print built-in preregistered theory presets")

    p_tl = sub.add_parser("theory-loop", help="run multi-round theory experimentation loop")
    p_tl.add_argument("--data", type=pathlib.Path, required=True, help="anonymized episodes_tensor.npz")
    p_tl.add_argument("--out", type=pathlib.Path, required=True)
    p_tl.add_argument("--theories", default="all", help="comma-separated theory ids or all")
    p_tl.add_argument("--theory-json", type=pathlib.Path, help="optional custom JSON list of theory specs")
    p_tl.add_argument("--rounds", type=int, default=2)
    p_tl.add_argument("--gens", type=int, default=60)
    p_tl.add_argument("--pop", type=int, default=128)
    p_tl.add_argument("--mc", type=int, default=32)
    p_tl.add_argument("--es-iters", type=int, default=60)
    p_tl.add_argument("--seed", type=int, default=0)
    p_tl.add_argument("--aodl-repo", type=str, default="")
    p_tl.add_argument("--force-numpy", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "list-theories":
        print(json.dumps(THEORY_PRESETS, indent=2))
        return 0

    specs = None
    if args.theory_json:
        specs = json.loads(args.theory_json.read_text(encoding="utf-8"))
    elif args.theories != "all":
        specs = [THEORY_PRESETS[t.strip()] for t in args.theories.split(",") if t.strip()]

    val_fn = None
    if args.aodl_repo and pathlib.Path(args.aodl_repo).exists():
        sys.path.insert(0, args.aodl_repo)
        from aodl_contract import validate as val_fn  # type: ignore

    summary = run_theory_loop(
        args.data, args.out, theories=specs, rounds=args.rounds, gens=args.gens,
        pop=args.pop, mc=args.mc, es_iters=args.es_iters, seed=args.seed,
        force_numpy=args.force_numpy, validator_fn=val_fn,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
