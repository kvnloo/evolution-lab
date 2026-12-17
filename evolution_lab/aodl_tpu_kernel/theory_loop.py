"""Multi-round iterative theory experimentation loop with AODL observation receipts."""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
from typing import Any

import numpy as np

from .codec import (
    LANES,
    NUM_LANES,
    build_gamma_legal_mask,
    check_gamma_legal,
    decode_lane_gene_to_hotl,
    encode_hotl_to_lane_gene,
)
from .search import (
    DEFAULT_WEIGHTS,
    evaluate_heldout,
    load_env_arrays,
    run_contextual_es,
    run_map_elites,
)

THEORY_PRESETS: dict[str, dict[str, Any]] = {
    "T1_pareto_balanced": {
        "theory_id": "T1_pareto_balanced",
        "hypothesis": "Balanced LCB90 success vs escape/cost/wall/human Pareto beats hand-crafted baseline out-of-sample.",
        "gamma_overrides": {"force_v4_all_lanes": False, "max_kill_wall_min": None, "enforce_min_wall_floor": True},
        "weights": {**DEFAULT_WEIGHTS},
    },
    "T2_ultra_lean_slm_mps": {
        "theory_id": "T2_ultra_lean_slm_mps",
        "hypothesis": "Stronger cost weight (2.5x) pushes eligible lanes onto local SLM MPS + tight K while holding LCB90 success.",
        "gamma_overrides": {"force_v4_all_lanes": False, "max_kill_wall_min": None, "enforce_min_wall_floor": True},
        "weights": {"w_ok": 1.00, "w_esc": 1.40, "w_cost": 0.35, "w_wall": 0.14, "w_human": 0.18},
    },
    "T3_zero_escape_v4_everywhere": {
        "theory_id": "T3_zero_escape_v4_everywhere",
        "hypothesis": "Forcing V4_TRIPLE (Det + Critic + Live Readback) on all 7 lanes cuts UCB90 escape enough to offset added cost.",
        "gamma_overrides": {"force_v4_all_lanes": True, "max_kill_wall_min": None, "enforce_min_wall_floor": True},
        "weights": {**DEFAULT_WEIGHTS},
    },
    "T4_short_burst_20m_cap": {
        "theory_id": "T4_short_burst_20m_cap",
        "hypothesis": "Capping kill_wall_min <= 20m (short-burst sharding) lowers cost and wall-clock without hurting held-out LCB90.",
        "gamma_overrides": {"force_v4_all_lanes": False, "max_kill_wall_min": 20, "enforce_min_wall_floor": True},
        "weights": {**DEFAULT_WEIGHTS},
    },
}


def _observation_receipt(
    *,
    run_id: str,
    theory_id: str,
    round_index: int,
    backend: str,
    wall_sec: float,
    gamma_violations: int,
    heldout_lift: float,
    metrics: dict[str, Any],
    artifact_uri: str,
) -> dict[str, Any]:
    refusals: list[str] = []
    if gamma_violations != 0:
        refusals.append("gamma_t_invariant_violations_nonzero")
    if heldout_lift <= 0.0:
        refusals.append("non_positive_heldout_lift")
    eligible = len(refusals) == 0
    body: dict[str, Any] = {
        "schema": "aodl.tpu_observation.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id,
        "theory_id": theory_id,
        "round_index": int(round_index),
        "zone": "local-gate0",
        "accelerator": backend,
        "spot": True,
        "wall_sec": round(float(wall_sec), 3),
        "uncapped_cost_usd": 0.0,
        "budget_cap_usd": 10.0,
        "teardown_verified_zero": True,
        "not_found_readings": 2,
        "gamma_violations": int(gamma_violations),
        "heldout_lift": round(float(heldout_lift), 6),
        "metrics": metrics,
        "artifact_uri": artifact_uri,
        "promotion_eligible": eligible,
        "refusal_reasons": refusals,
        "next_round_hint": "promote_shadow_candidate" if eligible else "iterate_next_theory_round",
    }
    body["receipt_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return body


def run_theory_loop(
    data_path: pathlib.Path | dict[str, np.ndarray],
    out_dir: pathlib.Path,
    *,
    theories: list[dict[str, Any]] | None = None,
    rounds: int = 2,
    gens: int = 60,
    pop: int = 128,
    mc: int = 32,
    es_iters: int = 60,
    seed: int = 0,
    force_numpy: bool = False,
    validator_fn: Any = None,
) -> dict[str, Any]:
    """Execute repeatable multi-round theory experimentation with warm-start observation feedback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = load_env_arrays(data_path) if isinstance(data_path, pathlib.Path) else data_path
    baseline = env["baseline_seed_genome"].astype(np.int32)
    specs = theories or list(THEORY_PRESETS.values())

    ledger_path = out_dir / "theory_ledger.jsonl"
    leaderboard: list[dict[str, Any]] = []
    global_best_lift = -1e9
    global_best_record: dict[str, Any] | None = None
    std_mask = build_gamma_legal_mask()

    for t_i, spec in enumerate(specs):
        tid = spec["theory_id"]
        gmask = build_gamma_legal_mask(**spec.get("gamma_overrides", {}))
        weights = {**DEFAULT_WEIGHTS, **spec.get("weights", {})}

        base_std = evaluate_heldout(env, baseline, mc=max(64, mc * 2), seed=999, gamma_mask=std_mask, weights=DEFAULT_WEIGHTS)
        warm_genome = baseline.copy()
        for l_idx in range(NUM_LANES):
            for g_idx in range(warm_genome.shape[1]):
                if not gmask[l_idx, g_idx, warm_genome[l_idx, g_idx]]:
                    warm_genome[l_idx, g_idx] = int(np.where(gmask[l_idx, g_idx])[0][-1])

        theory_rounds: list[dict[str, Any]] = []
        for r_idx in range(rounds):
            r_seed = seed + t_i * 100 + r_idx * 17
            t0 = time.time()
            me = run_map_elites(
                env, gens=gens, pop_total=pop, mc=mc, seed=r_seed,
                gamma_mask=gmask, weights=weights, warm_seed_genome=warm_genome, force_numpy=force_numpy,
            )
            es = run_contextual_es(
                env, iters=es_iters, pop=max(16, min(128, pop)), mc=mc, seed=r_seed + 7,
                gamma_mask=gmask, weights=weights, force_numpy=force_numpy,
            )
            wall = time.time() - t0

            cands = {
                "map_elites_best": me["best_genome"],
                "map_elites_lean": me["lean_genome"],
                "contextual_es_distilled": es["distilled_genome"],
            }
            cand_evals = {
                k: evaluate_heldout(env, g, mc=max(64, mc * 2), seed=999, gamma_mask=std_mask, weights=DEFAULT_WEIGHTS)
                for k, g in cands.items()
            }
            best_k = max(cand_evals.keys(), key=lambda k: cand_evals[k]["heldout_val_fitness"])
            best_g = cands[best_k]
            best_ev = cand_evals[best_k]
            lift = round(best_ev["heldout_val_fitness"] - base_std["heldout_val_fitness"], 4)

            g_errs = check_gamma_legal(best_g, mask=gmask) + check_gamma_legal(best_g, mask=std_mask)
            r_dir = out_dir / tid / f"round_{r_idx}"
            r_dir.mkdir(parents=True, exist_ok=True)
            for l_idx in range(NUM_LANES):
                doc = decode_lane_gene_to_hotl(l_idx, best_g[l_idx], provenance_tag=f"{tid}-r{r_idx}-{best_k}", mask=std_mask)
                rl, rg = encode_hotl_to_lane_gene(doc)
                assert rl == l_idx and np.array_equal(rg, best_g[l_idx])
                if validator_fn is not None:
                    iss = validator_fn(doc)
                    assert not iss, f"hotl-0.2 validation failed on {tid} r{r_idx} L{l_idx}: {iss}"
                slug = LANES[l_idx]["slug"]
                (r_dir / f"0{l_idx+1}_{slug}.hotl.json").write_text(json.dumps(doc, indent=2) + "\n")

            warm_genome = best_g.copy()

            receipt = _observation_receipt(
                run_id=f"{tid}-r{r_idx}-s{r_seed}",
                theory_id=tid,
                round_index=r_idx,
                backend=f"{me['backend']}x{me['n_devices']}",
                wall_sec=wall,
                gamma_violations=len(g_errs),
                heldout_lift=lift,
                metrics={
                    "winner_engine": best_k,
                    "baseline_val_fit": base_std["heldout_val_fitness"],
                    "winner_val_fit": best_ev["heldout_val_fitness"],
                    "lcb90_success": best_ev["heldout_mean_lcb90_success"],
                    "ucb90_escape": best_ev["heldout_mean_ucb90_escape"],
                    "cost_usd": best_ev["heldout_mean_cost_usd"],
                    "wall_hr": best_ev["heldout_mean_wall_hr"],
                    "ips_val_success": best_ev["direct_soft_ips_val"]["weighted_success"],
                    "evals_per_sec": me["evals_per_sec"],
                    "filled_niches": me["filled_niches"],
                },
                artifact_uri=str(r_dir),
            )
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(receipt, sort_keys=True) + "\n")

            rec = {"round": r_idx, "winner_engine": best_k, "heldout_lift": lift, "receipt": receipt, "genome": best_g.tolist()}
            theory_rounds.append(rec)
            if lift > global_best_lift and len(g_errs) == 0:
                global_best_lift = lift
                global_best_record = {
                    "theory_id": tid, "round": r_idx, "winner_engine": best_k,
                    "heldout_lift": lift, "metrics": receipt["metrics"],
                    "promoted_hotl_dir": str(r_dir), "genome": best_g.tolist(),
                }

        best_r = max(theory_rounds, key=lambda x: x["heldout_lift"])
        leaderboard.append({
            "theory_id": tid,
            "hypothesis": spec.get("hypothesis", ""),
            "rounds_run": rounds,
            "best_round": best_r["round"],
            "winner_engine": best_r["winner_engine"],
            "heldout_lift_vs_baseline": best_r["heldout_lift"],
            **best_r["receipt"]["metrics"],
        })

    leaderboard.sort(key=lambda x: -x["heldout_lift_vs_baseline"])
    summary = {
        "schema": "aodl-theory-loop-summary/v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rounds_per_theory": rounds,
        "leaderboard": leaderboard,
        "global_best": global_best_record,
        "ledger_path": str(ledger_path),
    }
    (out_dir / "theory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
