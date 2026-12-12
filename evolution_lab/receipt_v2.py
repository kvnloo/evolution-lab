"""ReceiptV2: the one outcome contract between experiment runners, the meta allocator and Kerdoios.

Every hill (inference, creative waves, SFT, engines, intelligence) writes the same row. Per-hill data goes in
`extra`; adding or renaming a top-level field changes `canonical_hash()` and breaks every sealed receipt.

Contract (frozen):
  verified   True only when a real, independent evaluation ran. Unverified rows are "no observation",
             never a keep and never a null.
  censored   preemption / infra outage -> status "infra_fail" (or preempted_or_infra_fail). The allocator
             leaves the posterior untouched.
  noise      baseline_aa_noise_pct comes from a measured A/A. None fails closed (treated as very noisy).
  evidence_hash  sha256 over every other field; a tampered row ingests as UNVERIFIED_NO_OBS.

Stdlib only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

AA_GATE_PCT = 3.0                     # timing A/A half-width target (a greedy match rate is NOT a sigma)
DEFAULT_NODE = "kerdoios-receipt-spine"
DEFAULT_PROBLEM = "kerdoios-oss-cascade"
INFRA_DEFECT_SUFFIX = "_unavailable"
CENSORED_STATUSES = ("preempted", "infra_fail", "oom")
QUALITY_TOL = 0.01


@dataclass
class ReceiptV2:
    # ProbeReceiptV1 fields
    receipt_id: str
    wave_id: str = ""
    cluster_id: str = ""
    problem: str = ""
    recipe_id: str = ""
    model_tier: str = ""
    hardware_sku: str = ""
    zone: str = ""
    wall_sec: float = 0.0
    cost_usd: float = 0.0
    baseline_metric: float = 0.0
    best_metric: float = 0.0
    higher_is_better: bool = True
    speedup_ratio: float = 1.0
    quality_delta: float = 0.0
    log_gain: float = 0.0
    log_gain_per_dollar: float = 0.0
    keep_rate: float = 0.0
    error_rate: float = 0.0
    cache_hit_rate: float = 0.0
    verified: bool = False
    status: str = "ok"
    notes: str = ""
    extra: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    # V2
    node_id: str = ""
    baseline_aa_noise_pct: float | None = None
    quality_baseline: float | None = None
    quality_candidate: float | None = None
    quality_floor: float | None = None
    preempted_or_infra_fail: bool = False
    metric_unit: str = ""
    evidence_hash: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "ReceiptV2":
        names = {f.name for f in dataclasses.fields(cls)}
        known = {k: v for k, v in d.items() if k in names}
        extra = dict(known.pop("extra", {}) or {})
        extra.update({k: v for k, v in d.items() if k not in names})
        return cls(extra=extra, **known)

    @property
    def censored(self) -> bool:
        return self.preempted_or_infra_fail or self.status in CENSORED_STATUSES

    def canonical_hash(self) -> str:
        d = dataclasses.asdict(self)
        d.pop("evidence_hash", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def seal(r: ReceiptV2) -> ReceiptV2:
    """Stamp evidence_hash. A row that is not verified keeps an empty hash (nothing to attest)."""
    r.evidence_hash = r.canonical_hash() if r.verified else ""
    return r


def _hash_ok(r: ReceiptV2) -> bool:
    return bool(r.evidence_hash) and r.evidence_hash == r.canonical_hash()


def verify_row(d: dict) -> tuple[bool, str]:
    r = ReceiptV2.from_dict(d)
    if not r.verified:
        return False, "not_verified"
    if not r.evidence_hash:
        return False, "missing_hash"
    if r.evidence_hash != r.canonical_hash():
        return False, "hash_mismatch"
    return True, "ok"


def verify_file(path: str) -> dict:
    """Verify ReceiptV2 rows. Legacy rows (no receipt_id) share some ledgers and are only counted."""
    counts: dict[str, int] = {}
    n = legacy = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if "receipt_id" not in d:
                legacy += 1
                continue
            n += 1
            why = verify_row(d)[1]
            counts[why] = counts.get(why, 0) + 1
    return {"rows": n, "verified_ok": counts.get("ok", 0), "reasons": counts, "legacy_rows": legacy}


def promotable(r: ReceiptV2, aa_gate_passed: bool = False) -> bool:
    """A receipt counts toward promotion only if verified, hash-intact, not censored, and A/A is measured and passing."""
    if r.censored or not r.verified or not _hash_ok(r):
        return False
    if aa_gate_passed:
        return True
    n = r.baseline_aa_noise_pct
    return n is not None and 0 < n <= AA_GATE_PCT


def append_receipt(path: str, r: ReceiptV2) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dataclasses.asdict(r), sort_keys=True, default=str) + "\n")


def _get(d: Any, k: str, default=None):
    return d.get(k, default) if isinstance(d, dict) else getattr(d, k, default)


def receipt_from_decision(decision: Any, *, node_id: str = DEFAULT_NODE, receipt_id: str | None = None,
                          aa_noise_pct: float | None = None, hardware_sku: str = "local-cpu",
                          code_sha: str = "", problem: str = DEFAULT_PROBLEM) -> ReceiptV2:
    """Map a Kerdoios CascadeDecision (object or dict) to a sealed ReceiptV2."""
    defects = list(_get(decision, "defects") or [])
    used = int(_get(decision, "frontier_tokens_used", 0) or 0)
    saved = int(_get(decision, "frontier_tokens_saved_est", 0) or 0)
    agreed = _get(decision, "critic_agreed")
    audited = bool(_get(decision, "shadow_audited"))
    tier = str(_get(decision, "resolved_tier", ""))
    infra = any(str(x).startswith("critic_") and str(x).endswith(INFRA_DEFECT_SUFFIX) for x in defects)
    verified = bool(agreed is not None and not infra and audited)
    rid = receipt_id or f"kerdoios:{_get(decision, 'repo', '')}:{tier}:{_get(decision, 'latency_ms', 0)}"
    extra = {"tier": tier, "arm": tier, "shadow_audited": audited, "critic_agreed": agreed,
             "models_used": list(_get(decision, "models_used") or []), "defects": defects}
    if code_sha:
        extra["code_sha"] = code_sha
    return seal(ReceiptV2(
        receipt_id=rid, node_id=node_id, problem=problem, hardware_sku=hardware_sku,
        wall_sec=float(_get(decision, "latency_ms", 0.0) or 0.0) / 1000.0,
        speedup_ratio=(used + saved) / max(used, 1), metric_unit="frontier_tokens",
        baseline_metric=float(used + saved), best_metric=float(used), higher_is_better=False,
        verified=verified, status="infra_fail" if infra else "ok", preempted_or_infra_fail=infra,
        baseline_aa_noise_pct=aa_noise_pct,
        quality_baseline=1.0 if verified else None,
        quality_candidate=(1.0 if agreed else 0.0) if verified else None, extra=extra))


def convert_legacy(src: str, dst: str, aa_noise_pct: float | None = None, *, node_id: str = DEFAULT_NODE,
                   problem: str = DEFAULT_PROBLEM) -> dict:
    """Legacy AntiRotBreaker outcome rows -> ReceiptV2 rows. Idempotent by receipt_id."""
    seen: set = set()
    if os.path.exists(dst):
        with open(dst, encoding="utf-8") as f:
            seen = {json.loads(x)["receipt_id"] for x in f if x.strip()}
    added = 0
    with open(src, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("critic_agreed"), bool):
                continue
            rid = f"kerdoios-legacy:{i}:{row.get('repo', '')}:{row.get('ts', '')}"
            if rid in seen:
                continue
            audited = bool(row.get("shadow_audited"))
            append_receipt(dst, seal(ReceiptV2(
                receipt_id=rid, node_id=node_id, problem=problem, verified=audited,
                baseline_aa_noise_pct=aa_noise_pct,
                quality_baseline=1.0 if audited else None,
                quality_candidate=(1.0 if row["critic_agreed"] else 0.0) if audited else None,
                extra={"arm": row.get("tier_id"), "legacy": True, "critic_score": row.get("critic_score")})))
            added += 1
    return {"added": added, "skipped_existing": len(seen)}


def to_kerdoios_observed(r: ReceiptV2, *, provider: str, model: str, task_type: str = "experiment") -> dict:
    """Bridge a receipt to one kvnloo/kerdoios observed.jsonl row (Observation.to_dict field names).

    completed/execution_completed: the run produced a result (False on infra censoring).
    verified_success: None unless the receipt is verified; then quality held within QUALITY_TOL of baseline
    (or True when no quality pair was recorded).
    measurement_state: complete (verified) | failed (censored) | partial (ran, unverified).
    """
    ran = not r.censored
    qb, qc = r.quality_baseline, r.quality_candidate
    quality_ok = True if not (qb and qc is not None) else (qb - qc) / qb <= QUALITY_TOL
    verified_success = (quality_ok if r.verified and ran else None)
    state = "complete" if (r.verified and ran) else "failed" if r.censored else "partial"
    out: dict[str, Any] = {
        "provider": provider, "model": model, "task_type": task_type, "completed": ran,
        "actual_cost": float(r.cost_usd), "retried": False, "recorded_at": float(r.ts),
        "execution_completed": ran, "verified_success": verified_success, "measurement_state": state,
        "latency_ms": float(r.wall_sec) * 1000.0, "capability_id": r.problem or None,
        "harness_id": r.node_id or None, "trace_id": r.receipt_id,
    }
    if r.censored:
        out["state_reason"] = f"censored:{r.status}"
    elif not r.verified:
        out["state_reason"] = "unverified_receipt"
    if r.metric_unit == "frontier_tokens":
        out["baseline_tokens"] = int(r.baseline_metric)
        out["actual_tokens"] = int(r.best_metric)
    # Kerdoios always serializes the V2 keys so null != missing; every other None is omitted.
    return {k: v for k, v in out.items() if v is not None or k in ("execution_completed", "verified_success")}
