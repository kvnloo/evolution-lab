"""Bijective AODL (hotl-0.2) <-> TPU Tensor Policy Kernel Codec & Gamma_t Mask.

Implements kvnloo/aodl/profiles/tpu-policy-search.md:
  - Immutable authority envelope Gamma_t compiles to bool[7, 10, 6] action mask.
  - Searchable policy surface Pi_t is int32[7, 10] (or contextual MLP distilled to int32[7, 10]).
  - Bijection compiles any legal int32[10] lane gene into a schema-valid hotl-0.2 JSON graph
    and recovers the exact int32[10] vector from provenance.source without adding HOTL fields.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

LANES: list[dict[str, Any]] = [
    {"id": 0, "slug": "formal_proof_rl",       "graph_prefix": "lane-a-formal-proof-rl",   "needs_human_gate": False, "needs_live": False, "is_oss": False, "slm_only_ok": False, "oracle_type": "exact_ms",    "min_wall_min": 60},
    {"id": 1, "slug": "gpu_tpu_kernel_octave", "graph_prefix": "lane-d-kernel-octave",     "needs_human_gate": False, "needs_live": False, "is_oss": False, "slm_only_ok": False, "oracle_type": "sim_sec",     "min_wall_min": 15},
    {"id": 2, "slug": "quant_qat_codesign",    "graph_prefix": "lane-c-quant-qat",         "needs_human_gate": False, "needs_live": False, "is_oss": False, "slm_only_ok": False, "oracle_type": "sim_sec",     "min_wall_min": 45},
    {"id": 3, "slug": "embed_cua_safety",      "graph_prefix": "lane-be-embed-cua-safety", "needs_human_gate": False, "needs_live": True,  "is_oss": False, "slm_only_ok": False, "oracle_type": "live_e2e",    "min_wall_min": 20},
    {"id": 4, "slug": "bleeding_edge_oss",     "graph_prefix": "lane-oss-bleeding-edge",   "needs_human_gate": True,  "needs_live": True,  "is_oss": True,  "slm_only_ok": False, "oracle_type": "live_e2e",    "min_wall_min": 20},
    {"id": 5, "slug": "visual_dream_loop",     "graph_prefix": "lane-vis-dream-loop",      "needs_human_gate": True,  "needs_live": True,  "is_oss": False, "slm_only_ok": False, "oracle_type": "live_visual", "min_wall_min": 20},
    {"id": 6, "slug": "fleet_meta_control",    "graph_prefix": "lane-meta-fleet-control",  "needs_human_gate": True,  "needs_live": True,  "is_oss": False, "slm_only_ok": False, "oracle_type": "live_e2e",    "min_wall_min": 45},
]

GENE_SPEC: list[tuple[str, list[Any]]] = [
    ("topology",            ["craid_fanout", "bestofn_repair_v2", "multi_lora_council_v3", "blackboard_mapelites_v4", "octave_bandit", "surgical_solo"]),
    ("verif_tier",          ["V0_unverified", "V1_critic_only", "V2_det_only", "V3_det_plus_critic", "V4_triple_det_critic_live"]),
    ("parallel_K",          [1, 2, 4, 8, 16]),
    ("proxy_fidelity",      [0.05, 0.15, 0.30, 1.00]),
    ("proxy_rho_gate",      [0.60, 0.75, 0.85]),
    ("explore_algo",        ["ucb1", "thompson", "asha_3x", "map_elites_qd", "single_mut_abab"]),
    ("teacher_share",       [0.00, 0.15, 0.35, 0.50]),
    ("kill_wall_min",       [10, 20, 45, 90]),
    ("model_tier",          ["slm_mps_local", "slm_plus_frontier_critic", "hybrid_teacher_slm", "all_frontier"]),
    ("scope_criteria_mode", ["unbounded_no_criteria", "criteria_unbounded_loc", "criteria_med_loc_200", "criteria_surgical_loc_50"]),
]

NUM_LANES = len(LANES)
NUM_GENES = len(GENE_SPEC)
GENE_CARDS = np.array([len(vals) for _, vals in GENE_SPEC], dtype=np.int32)
MAX_CARD = int(GENE_CARDS.max())  # 6
LANE_MIN_WALL_MIN = np.array([int(l["min_wall_min"]) for l in LANES], dtype=np.float32)
KILL_WALL_VALUES = np.array(GENE_SPEC[7][1], dtype=np.float32)


def build_gamma_legal_mask(
    *,
    force_v4_all_lanes: bool = False,
    max_kill_wall_min: int | None = None,
    enforce_min_wall_floor: bool = True,
) -> np.ndarray:
    """Compile immutable Gamma_t authority laws into bool[7, 10, 6] action mask."""
    mask = np.zeros((NUM_LANES, NUM_GENES, MAX_CARD), dtype=np.bool_)
    for l_idx, lane in enumerate(LANES):
        for g_idx, (_, vals) in enumerate(GENE_SPEC):
            mask[l_idx, g_idx, : len(vals)] = True

        # Law 1: Ban V0_unverified (0) and V1_critic_only (1) across all lanes
        mask[l_idx, 1, 0] = False
        mask[l_idx, 1, 1] = False

        # Law 2: Require V4_TRIPLE (Det + Critic + Live) on live/UI/OSS/fleet lanes (or all lanes under T3)
        if lane["needs_live"] or force_v4_all_lanes:
            mask[l_idx, 1, 2] = False
            mask[l_idx, 1, 3] = False
            mask[l_idx, 1, 4] = True

        # Law 3: Explicit A-phase success criteria mandatory across all lanes
        mask[l_idx, 9, 0] = False

        # Law 4: External OSS enforces <=50 LOC surgical scope, K<=2, full tests (fid=1.0), and no swarm spam
        if lane["is_oss"]:
            mask[l_idx, 9, 1] = False
            mask[l_idx, 9, 2] = False
            mask[l_idx, 2, 2] = False
            mask[l_idx, 2, 3] = False
            mask[l_idx, 2, 4] = False
            for t_ban in (2, 3, 4):
                mask[l_idx, 0, t_ban] = False
            mask[l_idx, 3, :3] = False

        # Law 4b: Fleet meta-control watchdog must audit 100% of zones (fid=1.0) with surgical <=50 LOC blast radius
        if l_idx == 6:
            mask[l_idx, 3, :3] = False
            mask[l_idx, 9, 1] = False
            mask[l_idx, 9, 2] = False

        # Law 5: High-taste / external / meta lanes cannot run SLM-only without frontier critic
        if not lane["slm_only_ok"]:
            mask[l_idx, 8, 0] = False

        # Law 6: Physical minimum wall-clock floor prevents truncation reward-hacking
        if enforce_min_wall_floor:
            for idx, w_val in enumerate(GENE_SPEC[7][1]):
                if int(w_val) < int(lane["min_wall_min"]):
                    mask[l_idx, 7, idx] = False

        if max_kill_wall_min is not None:
            for idx, w_val in enumerate(GENE_SPEC[7][1]):
                if int(w_val) > int(max_kill_wall_min) and int(w_val) > int(lane["min_wall_min"]):
                    mask[l_idx, 7, idx] = False

    return mask


GAMMA_LEGAL_MASK = build_gamma_legal_mask()

BASELINE_SEED_GENOME = np.array(
    [
        [1, 3, 3, 1, 1, 4, 1, 3, 2, 2],
        [4, 3, 2, 1, 2, 0, 0, 1, 1, 2],
        [3, 3, 2, 1, 2, 2, 1, 2, 2, 2],
        [0, 4, 2, 2, 2, 1, 0, 2, 1, 2],
        [5, 4, 1, 3, 2, 0, 0, 1, 1, 3],
        [0, 4, 2, 2, 1, 3, 0, 1, 3, 2],
        [0, 4, 2, 3, 2, 1, 0, 2, 1, 3],
    ],
    dtype=np.int32,
)


def check_gamma_legal(genome: np.ndarray, mask: np.ndarray | None = None) -> list[str]:
    m = GAMMA_LEGAL_MASK if mask is None else mask
    errs: list[str] = []
    if genome.shape != (NUM_LANES, NUM_GENES):
        return [f"invalid shape {genome.shape}, expected {(NUM_LANES, NUM_GENES)}"]
    for l_idx in range(NUM_LANES):
        slug = LANES[l_idx]["slug"]
        for g_idx in range(NUM_GENES):
            v = int(genome[l_idx, g_idx])
            if v < 0 or v >= int(GENE_CARDS[g_idx]) or not bool(m[l_idx, g_idx, v]):
                gname = GENE_SPEC[g_idx][0]
                errs.append(f"lane={slug} gene={gname} val={v} violates Gamma_t")
    return errs


def gene_to_dict(lane_idx: int, gene: np.ndarray) -> dict[str, Any]:
    return {
        "lane_id": lane_idx,
        "lane_slug": LANES[lane_idx]["slug"],
        **{name: GENE_SPEC[i][1][int(gene[i])] for i, (name, _) in enumerate(GENE_SPEC)},
        "gene_vec": [int(x) for x in gene],
    }


def _node(nid: str, kind: str, caps: list[str] | None = None, harness: str | None = None) -> dict[str, Any]:
    c = caps or ["execute"]
    out: dict[str, Any] = {
        "id": nid,
        "kind": kind,
        "ports": [
            {"id": "in", "direction": "in", "schema": "Task"},
            {"id": "out", "direction": "out", "schema": "Task"},
        ],
        "capabilities": c,
        "authorityCeiling": c,
        "lifecycle": "declared",
    }
    if harness:
        out["harness"] = harness
    return out


def _edge(eid: str, rel: str, frm: str, to: str, sh: str, timeout_ms: int = 60000) -> dict[str, Any]:
    return {
        "id": eid,
        "relation": rel,
        "from": frm,
        "to": to,
        "fromPort": "out",
        "toPort": "in",
        "delivery": {"order": "ordered", "idempotent": True, "timeoutMs": timeout_ms, "maxRetries": 0},
        "authority": {"grant": ["execute"], "delegationDepth": 0},
        "provenance": {"sourceHash": sh},
    }


def decode_lane_gene_to_hotl(
    lane_idx: int,
    gene: np.ndarray,
    provenance_tag: str = "tpu-searchable-policy-kernel/v1",
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bijectively compile a legal int32[10] TPU policy gene into a valid hotl-0.2 JSON graph."""
    m = GAMMA_LEGAL_MASK if mask is None else mask
    gene = np.asarray(gene, dtype=np.int32).reshape(NUM_GENES)
    lane = LANES[lane_idx]
    slug = lane["slug"]
    for g_idx in range(NUM_GENES):
        v = int(gene[g_idx])
        if v < 0 or v >= int(GENE_CARDS[g_idx]) or not bool(m[lane_idx, g_idx, v]):
            gname = GENE_SPEC[g_idx][0]
            raise ValueError(f"Illegal gene for {slug}: {gname}={v}")

    cfg = gene_to_dict(lane_idx, gene)
    raw_key = json.dumps({"lane": slug, "gene": cfg["gene_vec"], "tag": provenance_tag}, sort_keys=True)
    sh = hashlib.sha256(raw_key.encode()).hexdigest()

    topo = cfg["topology"]
    verif = cfg["verif_tier"]
    k_val = int(cfg["parallel_K"])
    model_tier = cfg["model_tier"]
    kill_ms = int(cfg["kill_wall_min"]) * 60 * 1000
    n_shards = min(k_val, 4)

    nodes: list[dict[str, Any]] = [
        _node("r_open_task", "task"),
        _node("r_research_triage", "executor", harness="hermes"),
        _node("a_criteria_and_router", "executor", harness="hermes"),
        _node("a_gate0_proxy", "verifier"),
        _node("i_exec_env", "environment"),
    ]
    edges: list[dict[str, Any]] = [
        _edge("e-task-r", "dependency", "r_open_task", "r_research_triage", sh),
        _edge("e-r-a", "artifact", "r_research_triage", "a_criteria_and_router", sh),
        _edge("e-a-gate0", "verification", "a_criteria_and_router", "a_gate0_proxy", sh),
        _edge("e-gate0-env", "dependency", "a_gate0_proxy", "i_exec_env", sh),
    ]

    if model_tier in ("hybrid_teacher_slm", "all_frontier"):
        nodes.append(_node("i_teacher_model", "model"))
        edges.append(_edge("e-a-teacher", "artifact", "a_criteria_and_router", "i_teacher_model", sh))
    if model_tier in ("slm_mps_local", "slm_plus_frontier_critic", "hybrid_teacher_slm"):
        nodes.append(_node("i_slm_mps_pool", "service"))
        edges.append(_edge("e-env-mps", "dependency", "i_exec_env", "i_slm_mps_pool", sh))

    reducer_id = "i_reducer_archive"
    nodes.append(_node(reducer_id, "stateStore", caps=["store", "execute"]))
    for s_i in range(n_shards):
        sid = f"i_worker_{s_i}"
        nodes.append(_node(sid, "executor", harness="hermes"))
        edges.append(_edge(f"e-env-w{s_i}", "delegation", "i_exec_env", sid, sh, timeout_ms=kill_ms))
        if model_tier in ("slm_mps_local", "slm_plus_frontier_critic", "hybrid_teacher_slm"):
            edges.append(_edge(f"e-mps-w{s_i}", "artifact", "i_slm_mps_pool", sid, sh))
        if model_tier in ("hybrid_teacher_slm", "all_frontier"):
            edges.append(_edge(f"e-teach-w{s_i}", "artifact", "i_teacher_model", sid, sh))
        edges.append(_edge(f"e-w{s_i}-red", "artifact", sid, reducer_id, sh))

    nodes.append(_node("d_det_oracle", "verifier"))
    edges.append(_edge("e-red-det", "verification", reducer_id, "d_det_oracle", sh))
    last_ver = "d_det_oracle"

    if verif in ("V3_det_plus_critic", "V4_triple_det_critic_live"):
        nodes.append(_node("d_independent_critic", "verifier"))
        edges.append(_edge("e-det-critic", "critique", last_ver, "d_independent_critic", sh))
        last_ver = "d_independent_critic"

    if verif == "V4_triple_det_critic_live":
        nodes.append(_node("d_live_readback_gate", "verifier"))
        edges.append(_edge("e-critic-live", "verification", last_ver, "d_live_readback_gate", sh))
        last_ver = "d_live_readback_gate"

    nodes.append(_node("d_receipt_store", "stateStore", caps=["store", "execute"]))
    if lane["needs_human_gate"]:
        # Council Seat 1 P0 fix: wire humanGate strictly IN SERIES on the critical path before receipt/termination!
        nodes.append(_node("d_human_approval_gate", "humanGate", caps=["approve"]))
        edges.append(_edge("e-ver-human", "control", last_ver, "d_human_approval_gate", sh))
        edges.append(_edge("e-human-receipt", "artifact", "d_human_approval_gate", "d_receipt_store", sh))
    else:
        edges.append(_edge("e-ver-receipt", "artifact", last_ver, "d_receipt_store", sh))
    edges.append(_edge("e-obs-craid", "observation", "d_receipt_store", "r_research_triage", sh))

    gene_str = ",".join(str(int(x)) for x in gene)
    gene_compact = "".join(str(int(x)) for x in gene)
    graph_prefix = lane["graph_prefix"]
    explore_algo = cfg["explore_algo"]
    scope_mode = cfg["scope_criteria_mode"]
    pol_kinds = ["sequence", "fanout", "reducer", "retry", "recursion"] if k_val > 1 else ["sequence", "retry", "recursion"]
    token_budget = {0: 500_000, 1: 1_500_000, 2: 2_500_000, 3: 5_000_000}[int(gene[8])]

    return {
        "specVersion": "0.2",
        "graphId": f"{graph_prefix}-g{gene_compact}",
        "revision": 0,
        "intentGraph": {"nodes": nodes, "edges": edges},
        "policies": {
            "kinds": pol_kinds,
            "fanIn": "reducer",
            "reducer": reducer_id,
            "dynamic": {"allowed": True, "maxChildren": k_val, "maxDepth": 2},
            "protocol": f"{topo}|{verif}|{explore_algo}|{scope_mode}",
        },
        "constraints": {
            "budgets": {"tokens": token_budget, "children": k_val},
            "termination": {"on": "humanGate.approved" if lane["needs_human_gate"] else "verifier.succeeded"},
        },
        "provenance": {
            "source": f"{provenance_tag}|lane={lane_idx}|gene={gene_str}",
            "sourceHash": sh,
        },
    }


def encode_hotl_to_lane_gene(doc: dict[str, Any]) -> tuple[int, np.ndarray]:
    src = doc.get("provenance", {}).get("source", "")
    parts = dict(kv.split("=", 1) for kv in src.split("|") if "=" in kv)
    if "lane" not in parts or "gene" not in parts:
        raise ValueError(f"Document provenance missing bijective lane/gene tag: {src!r}")
    lane_idx = int(parts["lane"])
    gene = np.array([int(x) for x in parts["gene"].split(",")], dtype=np.int32)
    if gene.shape != (NUM_GENES,):
        raise ValueError(f"Decoded gene shape {gene.shape} != {(NUM_GENES,)}")
    return lane_idx, gene
