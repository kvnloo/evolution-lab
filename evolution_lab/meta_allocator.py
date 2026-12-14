"""meta_allocator: a probabilistic allocator for which experiment to run next, on any hill.

The core knows nothing about a domain. A problem is a JSON/dict config (lanes, hardware, pricing, nodes);
every hill (LLM inference, creative waves, SFT, an engine, an intelligence stack) supplies its own.
Observations arrive as ReceiptV2 rows (evolution_lab.receipt_v2).

Statistics (each fixes a defect of a naive bandit router):
  1. Signed utility. A quality-floor breach is QUALITY_FAIL: negative utility, FALSIFIED_KILL. No max(0, .).
  2. Anytime-valid e-process. M_t = mean_j prod(1 + lam_j * x_t), x in [-1, 1], fixed lam_j < 1.
     E_H0[x] <= 0, so Ville gives P(sup M >= 20) <= 0.05 at any stopping time.
  3. Noise-normalized reward: x = clip(u / (K * sigma_AA * sqrt2) - margin, -1, 1). Missing A/A fails closed.
  4. Preemption / infra failure is censored: infra_retries goes up, posterior and e-values do not move.
  5. Dynamic hardware/transfer registry. Unknown hardware has platform "unknown" and transfer 0.
  6. Seeded Thompson sampling over posterior draws.
  7. Killed or blocked nodes are never ranked or funded.
  8. Roofline prior: mu0 = shrink * log(ceiling / current). A node above its ceiling triggers council.
  9. A separate futility e-process (bets on -x) kills nodes that are consistently worse.
 10. A quality drop > QUALITY_TOL cannot be bought back by speed: u = min(log s, 0) + W * log(qc / qb).

Allocation: eligibility gate (graveyard, owner block, decision_changed + threshold, runner, quota, spend
authorization, A/A noise gate, stall hold) -> mandatory measurements -> EVSI per shadow-priced $ (research) or
EIG per $ (measurement) -> Thompson sampling over arms inside a funded climb. WIP cap. Do-nothing is an action.
Council escalation: 3 stalls -> review, fresh profiling, retarget or record a measured null.

Stdlib + numpy only. No network, no I/O except save/load.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

from evolution_lab.receipt_v2 import AA_GATE_PCT, QUALITY_TOL, ReceiptV2

# ---------------------------------------------------------------- constants
E_THRESHOLD = 20.0                    # promote and futility-kill threshold (alpha = 0.05 by Ville)
LAMBDAS = (0.25, 0.5, 0.75, 0.9)      # mixture grid
K_NOISE = 2.0                         # x saturates at a 2-sigma paired effect
MARGIN_Z = 0.02                       # makes E_H0[x] <= 0 robust to slight skew
W_QUALITY = 4.0                       # weight of log quality ratio in utility
BREACH_PENALTY = 5.0
KEEP_LOG = math.log(1.05)             # a "keep" needs >= 1.05x utility
NOISE_FLOOR_PCT = 0.5
UNKNOWN_NOISE_PCT = 30.0              # missing A/A noise fails closed to "very noisy"
MAX_INFRA_RETRIES = 5
PRIOR_SHRINK = 0.25
DEPENDENCY_DISCOUNT = 0.5
G2_MAX_FAIL = 0.05
G3_MIN_ELASTICITY = 0.65
G4_MAX_STALE = 0.25
DECISION_WINDOW_SEC = 6 * 3600.0
COUNCIL_STALL_N = 3
COUNCIL_EVERY_N = 10
MAX_ACTIVE = 3
LAMBDA_ATTENTION = 30.0               # default $/hour of owner attention
LAMBDA_FRONTIER_PER_MTOK = 5.0        # default $/M external-model tokens
LAMBDA_LEDGER = 10.0                  # default $ per unit unverified-receipt fraction (ledger debt)
VALUE_USD_PER_NAT = 200.0             # $ per nat of expected log-gain decision value
VALUE_USD_PER_EIG_NAT = 10.0          # $ per nat of information from a measurement node
STATUSES = ("OPEN", "EXPLORE", "PROMOTE", "FALSIFIED_KILL", "CENSORED_BLOCKED", "DEFER")
NODE_KINDS = ("research", "measurement")
GRAVE_STATES = ("MEASURED_NULL", "QUALITY_FAIL", "PHYSICAL_BOUND", "POLICY_STOP", "CENSORED")
INVALID_PROCEDURES = (
    "multiplying speedup ratios across axes (blend with Amdahl instead)",
    "using a match rate or other non-timing rate as a timing sigma",
    "max(0, .) clipping of utility",
    "counting infra/preemption failures as nulls",
    "promoting on a point estimate without the A/A half-width",
    "tuning on a sealed holdout split",
)
DEFAULT_COUNCIL_SEATS = (
    "Pricing seat: reprice the top allocations with EVSI; challenge the priors on any grade-A node.",
    "Cross-exam seat: record retractions and side-swaps; rule on graveyard re-proposals.",
)


def _today() -> date:
    v = os.environ.get("META_ALLOCATOR_TODAY")
    return date.fromisoformat(v) if v else date.today()


def _phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _Phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def evsi_normal(mu: float, var: float, sig2: float, t: float = KEEP_LOG) -> float:
    """EVSI of one more observation (noise sig2) for 'adopt iff theta > t' vs do nothing.
    Preposterior sd s = var/sqrt(var+sig2). EVSI = s*phi(d/s) + d*Phi(d/s) - max(d, 0) >= 0."""
    if var <= 0:
        return 0.0
    s = var / math.sqrt(var + sig2)
    d = mu - t
    if s < 1e-12:
        return 0.0
    z = d / s
    return max(s * _phi(z) + d * _Phi(z) - max(d, 0.0), 0.0)


# ---------------------------------------------------------------- pricing
@dataclass
class Pricing:
    """Shadow prices in USD-equivalent. Everything domain-specific lives here, not in the core."""
    hour_usd: dict = field(default_factory=dict)          # platform -> $/hour of wall clock ("unknown" = fallback)
    verify_hour_usd: float = 1.0                          # $/hour of verification on the bottleneck machine
    attention_hour_usd: float = LAMBDA_ATTENTION
    frontier_mtok_usd: float = LAMBDA_FRONTIER_PER_MTOK
    ledger_usd: float = LAMBDA_LEDGER
    credit_discounts: list = field(default_factory=list)  # [{platform, mult, through: ISO date}]

    def __post_init__(self):
        for d in self.credit_discounts:
            if set(d) != {"platform", "mult", "through"}:
                raise ValueError(f"credit discount needs platform, mult, through: {d}")
            date.fromisoformat(d["through"])

    def hour(self, platform: str) -> float:
        return float(self.hour_usd.get(platform, self.hour_usd.get("unknown", 1.0)))

    def multiplier(self, platform: str, today: date) -> float:
        m = 1.0
        for d in self.credit_discounts:
            if d["platform"] == platform and today <= date.fromisoformat(d["through"]):
                m *= float(d["mult"])
        return m


# ---------------------------------------------------------------- data model
@dataclass
class HypothesisNode:
    id: str
    lane: str
    mechanism_family: str
    hardware_target: str
    roofline_ceiling_x: float = 1.0
    current_measured_x: float = 1.0
    headroom_ratio: float = 0.0               # computed as ceiling/current when 0
    quality_floor: float = 0.0
    cost_usd_est: float = 0.0
    wall_hours_est: float = 1.0
    transfer_targets: dict = field(default_factory=dict)   # hw -> weight in [0, 1]
    falsifier: str = ""
    status: str = "OPEN"
    graveyard_reason: str = ""
    parent_ids: list = field(default_factory=list)
    abab_grade: str = ""
    # posterior and bookkeeping
    noise_pct: float = 5.0
    mu: float = float("nan")
    var: float = float("nan")
    e_promote: list = field(default_factory=lambda: [1.0] * len(LAMBDAS))
    e_futility: list = field(default_factory=lambda: [1.0] * len(LAMBDAS))
    n_obs: int = 0
    infra_retries: int = 0
    unverified: int = 0
    epoch: int = 0
    code_sha: str = ""
    receipt_ids: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)   # per receipt: ok|infra|unverified|breach
    scale_obs: list = field(default_factory=list)  # [epoch, scale, throughput]
    latencies: list = field(default_factory=list)
    notes: str = ""
    # eligibility / allocation
    decision_changed: str = ""                # which decision the result flips
    threshold: str = ""                       # the pre-registered number that flips it
    has_runner: bool = True
    node_kind: str = "research"               # research | measurement
    mandatory: bool = False
    owner_block: str = ""                     # standing owner ask that blocks dispatch (never overridden)
    reopen_gate: str = ""                     # DEFER: what reopens it
    verify_hours: float = 0.0
    attention_hours: float = 0.0
    frontier_mtok: float = 0.0
    decision_weight: float = 1.0
    dedupe_key: str = ""
    active: bool = False
    arms: list = field(default_factory=list)
    arm_stats: dict = field(default_factory=dict)   # arm -> [wins, losses]
    nonkeep_streak: int = 0
    stalls: int = 0
    consensus_bucket: str = ""

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"bad status {self.status}")
        if self.node_kind not in NODE_KINDS:
            raise ValueError(f"bad node_kind {self.node_kind}")
        if not self.headroom_ratio:
            self.headroom_ratio = self.roofline_ceiling_x / max(self.current_measured_x, 1e-9)
        if math.isnan(self.mu):
            lh = math.log(max(self.headroom_ratio, 1e-9))
            self.mu = PRIOR_SHRINK * lh
            self.var = (0.5 * abs(lh) + 0.15) ** 2

    @property
    def signature(self) -> tuple:
        return (self.lane, self.mechanism_family, self.hardware_target)

    @property
    def e_value(self) -> float:
        return float(np.mean(self.e_promote))

    @property
    def e_fut(self) -> float:
        return float(np.mean(self.e_futility))


_NODE_FIELDS = {f.name for f in dataclasses.fields(HypothesisNode)}
_NODE_REQUIRED = ("id", "lane", "mechanism_family", "hardware_target")


def node_from_dict(d: dict) -> HypothesisNode:
    """Validate a node config at the boundary: unknown or missing keys raise ValueError."""
    unknown = set(d) - _NODE_FIELDS
    missing = [k for k in _NODE_REQUIRED if k not in d]
    if unknown or missing:
        raise ValueError(f"node {d.get('id', '?')}: unknown={sorted(unknown)} missing={missing}")
    return HypothesisNode(**d)


# ---------------------------------------------------------------- e-process math
def paired_sigma(noise_pct: float | None) -> float:
    if noise_pct is None or noise_pct <= 0:
        noise_pct = UNKNOWN_NOISE_PCT
    return max(noise_pct, NOISE_FLOOR_PCT) / 100.0 * math.sqrt(2.0)


def reward_x(utility: float, noise_pct: float | None) -> float:
    """Noise-normalized bet input in [-1, 1]. Symmetric noise gives E_H0[x] = -MARGIN_Z <= 0."""
    return float(np.clip(utility / (K_NOISE * paired_sigma(noise_pct)) - MARGIN_Z, -1.0, 1.0))


def mixture_wealth(xs: np.ndarray) -> np.ndarray:
    """xs: (trials, T) in [-1, 1]. Returns the running sup of the mixture wealth, (trials,)."""
    lam = np.asarray(LAMBDAS)[None, None, :]
    return np.cumprod(1.0 + lam * xs[:, :, None], axis=1).mean(axis=2).max(axis=1)


def h0_monte_carlo(trials: int = 10000, length: int = 20, seed: int = 0,
                   noise_pct: float = 29.5, threshold: float = E_THRESHOLD) -> dict:
    """False-promote rate under H0 (true gain = 0). Three noise shapes, worst one reported."""
    rng = np.random.default_rng(seed)
    sp = paired_sigma(noise_pct)
    sig = sp * K_NOISE
    shapes = {
        "gaussian": rng.normal(0.0, sp, size=(trials, length)),
        "student_t3": rng.standard_t(3, size=(trials, length)) * sp / math.sqrt(3.0),
        "rademacher": rng.choice([-1.0, 1.0], size=(trials, length)) * (1.0 + MARGIN_Z) * sig,  # |x| = 1
    }
    out = {k: float((mixture_wealth(np.clip(u / sig - MARGIN_Z, -1, 1)) >= threshold).mean())
           for k, u in shapes.items()}
    out["max_rate"] = max(out.values())
    out["trials"], out["length"], out["threshold"] = trials, length, threshold
    return out


def ebh(evalues: dict, alpha: float = 0.05) -> list:
    """e-BH (Wang & Ramdas 2022): reject the k largest e-values, where e_(k) >= K/(alpha k)."""
    items = sorted(evalues.items(), key=lambda kv: -kv[1])
    K, kmax = len(items), 0
    for k, (_, e) in enumerate(items, 1):
        if e >= K / (alpha * k):
            kmax = k
    return [nid for nid, _ in items[:kmax]]


# ---------------------------------------------------------------- the allocator
class MetaAllocator:
    def __init__(self, pricing: Pricing | None = None):
        self.pricing = pricing or Pricing()
        self.lanes: dict = {}         # lane -> {"description": str}
        self.hardware: dict = {}      # hw -> {"platform": str, ...attrs}
        self.nodes: dict = {}         # id -> HypothesisNode
        self.graveyard: dict = {}     # id -> {signature, reason, falsifier, reproposals: [], state}
        self.experiments_since_council = 0
        self.consecutive_nonkeep = 0
        self.council_log: list = []
        self.provenance: dict = {}
        self.meta: dict = {}

    # ---- registry
    def register_lane(self, lane: str, description: str = "") -> None:
        self.lanes.setdefault(lane, {"description": description})

    def register_hardware(self, hw: str, platform: str = "unknown", **attrs) -> None:
        cur = self.hardware.setdefault(hw, {"platform": platform})
        cur.update(attrs)
        if platform != "unknown":
            cur["platform"] = platform

    def platform(self, hw: str) -> str:
        return self.hardware.get(hw, {}).get("platform", "unknown")

    # ---- proposals and graveyard
    def _dead_signature(self, node: HypothesisNode) -> str | None:
        for gid, g in self.graveyard.items():
            if gid == node.id or tuple(g["signature"]) == node.signature:
                return gid
        return None

    def propose(self, node: HypothesisNode, falsifier_breaking_change: str = "") -> bool:
        dead = self._dead_signature(node)
        if dead is not None:
            if not falsifier_breaking_change.strip():
                return False
            if node.id == dead:
                raise ValueError("re-proposal needs a new id (the killed node stays in the graveyard)")
            self.graveyard[dead]["reproposals"].append(
                {"new_id": node.id, "change": falsifier_breaking_change, "ts": time.time()})
            node.parent_ids = list(dict.fromkeys(list(node.parent_ids) + [dead]))
            node.notes = (node.notes + f" reproposed over {dead}: {falsifier_breaking_change}").strip()
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id {node.id}")
        self.register_lane(node.lane)
        if node.hardware_target not in self.hardware:
            self.register_hardware(node.hardware_target)
        self.nodes[node.id] = node
        if node.status == "FALSIFIED_KILL":
            self._bury(node, node.graveyard_reason or "SEEDED_KILL")
        return True

    @staticmethod
    def _grave_state(reason: str) -> str:
        r = reason.upper()
        if "QUALITY_FAIL" in r:
            return "QUALITY_FAIL"
        if "PHYSICAL" in r:
            return "PHYSICAL_BOUND"
        if "COUNCIL_STOP" in r or "POLICY" in r:
            return "POLICY_STOP"
        if "INFRA" in r or "CENSOR" in r:
            return "CENSORED"
        return "MEASURED_NULL"

    def _bury(self, node: HypothesisNode, reason: str, state: str | None = None) -> None:
        node.status, node.graveyard_reason = "FALSIFIED_KILL", reason
        node.active = False
        self.graveyard.setdefault(node.id, {"signature": list(node.signature), "reason": reason,
                                            "falsifier": node.falsifier, "reproposals": [],
                                            "state": state or self._grave_state(reason)})

    def bury_signature(self, gid: str, lane: str, family: str, hw: str, state: str, reason: str,
                       evidence: str = "") -> None:
        """Graveyard entry with no live node (measured elsewhere). Blocks re-proposal of the signature."""
        if state not in GRAVE_STATES:
            raise ValueError(f"bad graveyard state {state}")
        self.graveyard.setdefault(gid, {"signature": [lane, family, hw], "reason": reason, "falsifier": "",
                                        "reproposals": [], "state": state, "evidence": evidence})

    # ---- ingest
    def ingest(self, r: ReceiptV2) -> str:
        nid = r.node_id or r.recipe_id
        if not nid:
            raise ValueError(f"receipt {r.receipt_id} has no node_id/recipe_id")
        node = self.nodes.get(nid)
        if node is None:   # dynamic: unknown node, auto-registered with no roofline (headroom 1)
            hw = r.hardware_sku or "unknown"
            if hw not in self.hardware:
                self.register_hardware(hw)
            self.propose(HypothesisNode(nid, lane=r.problem or "auto", mechanism_family=nid, hardware_target=hw,
                                        notes="auto-created from receipt; no roofline"))
            node = self.nodes[nid]
        if r.receipt_id in node.receipt_ids:
            return "DUPLICATE"
        if node.status in ("FALSIFIED_KILL", "PROMOTE"):
            return f"IGNORED_{node.status}"
        node.receipt_ids.append(r.receipt_id)
        node.active = False
        if node.status == "OPEN":
            node.status = "EXPLORE"
        if r.wall_sec:
            node.latencies.append(float(r.wall_sec))
        sha = str(r.extra.get("code_sha", ""))
        if sha and sha != node.code_sha:
            if node.code_sha:
                node.epoch += 1
            node.code_sha = sha

        # 1. censoring: the posterior and e-values are left untouched
        if r.censored:
            node.infra_retries += 1
            node.outcomes.append("infra")
            if node.infra_retries >= MAX_INFRA_RETRIES:
                node.status, node.graveyard_reason = "CENSORED_BLOCKED", "INFRA_RETRIES_EXHAUSTED"
            return "CENSORED"
        # 2. unverified or tampered receipts count as no observation (not a null, not a kill)
        if r.evidence_hash and r.evidence_hash != r.canonical_hash():
            r.verified = False
        if not r.verified:
            node.unverified += 1
            node.outcomes.append("unverified")
            return "UNVERIFIED_NO_OBS"
        if not r.evidence_hash:
            r.evidence_hash = r.canonical_hash()

        # 3. signed utility and the asymmetric quality gate
        s = max(float(r.speedup_ratio), 1e-9)
        u = math.log(s)
        qb, qc = r.quality_baseline, r.quality_candidate
        floor = max(node.quality_floor, r.quality_floor or 0.0)
        if qb and qc and qb > 0 and qc > 0:
            if (qb - qc) / qb > QUALITY_TOL:          # speed cannot buy back a real quality drop
                u = min(u, 0.0)
            u += W_QUALITY * math.log(qc / qb)
        breach = qc is not None and floor > 0 and qc < floor
        if breach:
            shortfall = (floor - qc) / floor
            u = -BREACH_PENALTY * (1.0 + shortfall) + min(math.log(s), 0.0)
        noise = r.baseline_aa_noise_pct
        x = reward_x(u, noise)
        sig2 = paired_sigma(noise) ** 2
        v_new = 1.0 / (1.0 / node.var + 1.0 / sig2)
        node.mu, node.var = v_new * (node.mu / node.var + u / sig2), v_new
        node.e_promote = [w * (1 + l * x) for w, l in zip(node.e_promote, LAMBDAS)]
        node.e_futility = [w * (1 - l * x) for w, l in zip(node.e_futility, LAMBDAS)]
        node.n_obs += 1
        sc, tp = r.extra.get("scale"), r.extra.get("throughput")
        if sc and tp:
            node.scale_obs.append([node.epoch, float(sc), float(tp)])

        self.experiments_since_council += 1
        measure_done = node.node_kind == "measurement" and bool(r.extra.get("threshold_met"))
        # a measurement node is judged by its threshold, not by a gain: a completed one is never a non-keep
        keep = (not breach) and (u >= KEEP_LOG or node.node_kind == "measurement")
        self.consecutive_nonkeep = 0 if keep else self.consecutive_nonkeep + 1
        if keep:
            node.nonkeep_streak = 0
        else:
            node.nonkeep_streak += 1
            if node.nonkeep_streak % COUNCIL_STALL_N == 0:
                node.stalls += 1
        arm = r.extra.get("arm")
        if arm:
            st = node.arm_stats.setdefault(str(arm), [0, 0])
            st[0 if keep else 1] += 1

        if breach:
            node.outcomes.append("breach")
            self._bury(node, f"QUALITY_FAIL: {qc:.3f} < floor {floor:.3f} (utility {u:+.2f})")
            return "QUALITY_FAIL"
        node.outcomes.append("ok")
        if measure_done:
            node.status = "PROMOTE"
            return "PROMOTE"
        if node.e_fut >= E_THRESHOLD:
            self._bury(node, f"FUTILITY_E: e_fut={node.e_fut:.1f} >= {E_THRESHOLD}")
            return "FALSIFIED_KILL"
        if node.e_value >= E_THRESHOLD and self.fail_rate(node) <= G2_MAX_FAIL:
            # an unmeasured or failing A/A cannot promote, even with a large e-value
            if not self.aa_gate_passed() and node.node_kind != "measurement" and \
                    not (noise is not None and 0 < noise <= AA_GATE_PCT):
                return "AA_HELD"
            node.status = "PROMOTE"
            return "PROMOTE"
        return "UPDATED"

    # ---- criticality gate
    @staticmethod
    def fail_rate(node: HypothesisNode, window: int = 20) -> float:
        recent = node.outcomes[-window:]
        if not recent:
            return 1.0
        return sum(o in ("infra", "unverified") for o in recent) / len(recent)

    @staticmethod
    def elasticity(node: HypothesisNode) -> float | None:
        pts = [(s, t) for e, s, t in node.scale_obs if e == node.epoch and s > 0 and t > 0]
        if len({s for s, _ in pts}) < 2:
            return None
        X = np.log([s for s, _ in pts])
        Y = np.log([t for _, t in pts])
        return float(np.polyfit(X, Y, 1)[0])

    def criticality_gate(self, node: HypothesisNode) -> dict:
        a = self.elasticity(node)
        rho = (float(np.percentile(node.latencies, 75)) / DECISION_WINDOW_SEC) if node.latencies else None
        g = {"G1_evidence": node.e_value >= E_THRESHOLD,
             "G2_fail_rate": self.fail_rate(node) <= G2_MAX_FAIL,
             "G3_elasticity": a is not None and a >= G3_MIN_ELASTICITY,
             "G4_freshness": rho is not None and rho <= G4_MAX_STALE}
        return {"gates": g, "alpha_hat": a, "rho_stale": rho, "e": node.e_value,
                "fail_rate": self.fail_rate(node),
                "verdict": "EXPAND_GEOMETRIC_3X" if all(g.values()) else "HOLD_DEBUG"}

    # ---- scoring
    def transferability(self, node: HypothesisNode, target: str) -> float:
        if target == "all" or self.platform(node.hardware_target) == target:
            return 1.0
        ws = [float(w) for hw, w in node.transfer_targets.items() if self.platform(hw) == target]
        return max(ws, default=0.0)

    def cost_effective(self, node: HypothesisNode, today: date | None = None) -> float:
        """Shadow cost: credit $ x discount + wall hours + verify hours + attention + external tokens + ledger debt."""
        p, plat = self.pricing, self.platform(node.hardware_target)
        usd = node.cost_usd_est * p.multiplier(plat, today or _today())
        hours = p.hour(plat) * node.wall_hours_est + p.verify_hour_usd * node.verify_hours
        ledger = p.ledger_usd * node.unverified / len(node.outcomes) if node.outcomes else 0.0
        return max(usd + hours + p.attention_hour_usd * node.attention_hours
                   + p.frontier_mtok_usd * node.frontier_mtok + ledger, 0.01)

    # ---- gate and allocation
    def aa_gate_passed(self) -> bool:
        if self.meta.get("aa_gate_passed"):
            return True
        aa = self.nodes.get(self.meta.get("aa_node", ""))
        return aa is not None and aa.status == "PROMOTE"

    def _parent_killed(self, n: HypothesisNode) -> bool:
        return any(self.nodes.get(p) and self.nodes[p].status == "FALSIFIED_KILL"
                   for p in n.parent_ids if p not in self.graveyard or
                   not any(rp["new_id"] == n.id for rp in self.graveyard[p]["reproposals"]))

    def gate(self, n: HypothesisNode, today: date | None = None, authorized_usd: float | None = None) -> str:
        """First failing check wins. Only ELIGIBLE nodes are ever scored or funded."""
        auth = self.meta.get("authorized_usd", 0.0) if authorized_usd is None else authorized_usd
        if n.id in self.graveyard or n.status == "FALSIFIED_KILL":
            return "GRAVEYARD"
        if n.status in ("CENSORED_BLOCKED", "PROMOTE", "DEFER"):
            return n.status
        if self._parent_killed(n):
            return "PARENT_KILLED"
        if n.stalls > self.meta.get("stalls_reviewed", {}).get(n.id, 0):
            return "STALL_HOLD"
        if n.owner_block:
            return "OWNER_BLOCKED"
        if not (n.decision_changed.strip() and n.threshold.strip()):
            return "NO_DECISION"
        if not n.has_runner:
            return "NEEDS_RUNNER"
        hw = self.hardware.get(n.hardware_target, {})
        if "quota" in hw and hw.get("quota_used", 0) >= hw["quota"]:
            return "QUOTA_BLOCKED"
        if n.cost_usd_est > auth + 1e-9:
            return "NEEDS_SPEND_AUTH"
        if n.node_kind == "research" and n.noise_pct > AA_GATE_PCT and not self.aa_gate_passed():
            return "AA_GATED"
        return "ELIGIBLE"

    def decision_value(self, n: HypothesisNode, target: str = "all") -> dict:
        xfer = self.transferability(n, target)
        sig2 = paired_sigma(n.noise_pct) ** 2
        if n.node_kind == "measurement":
            eig = 0.5 * math.log1p(n.var / sig2)
            unlocked = [d for d in self.nodes.values() if n.id in d.parent_ids
                        and d.status in ("OPEN", "EXPLORE")]
            if self.meta.get("aa_node") == n.id:
                unlocked += [d for d in self.nodes.values() if d.node_kind == "research"
                             and d.status in ("OPEN", "EXPLORE") and d.noise_pct > AA_GATE_PCT
                             and d not in unlocked]
            dep = sum(evsi_normal(d.mu, d.var, paired_sigma(d.noise_pct) ** 2) * d.decision_weight
                      for d in unlocked)
            value = (VALUE_USD_PER_EIG_NAT * n.decision_weight * xfer * eig
                     + VALUE_USD_PER_NAT * DEPENDENCY_DISCOUNT * dep)
            return {"kind": "measurement", "eig": eig, "evsi": 0.0, "unlocks": len(unlocked), "value": value}
        ev = evsi_normal(n.mu, n.var, sig2)
        return {"kind": "research", "eig": 0.5 * math.log1p(n.var / sig2), "evsi": ev, "unlocks": 0,
                "value": VALUE_USD_PER_NAT * n.decision_weight * xfer * ev}

    @staticmethod
    def ts_arm(n: HypothesisNode, seed: int = 0) -> str:
        """Thompson sampling, only inside a funded climb: Beta(1+w, 1+l) per arm."""
        if not n.arms:
            return ""
        h = int(hashlib.sha256(f"{n.id}:{seed}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        draws = [rng.beta(1 + n.arm_stats.get(a, [0, 0])[0], 1 + n.arm_stats.get(a, [0, 0])[1]) for a in n.arms]
        return n.arms[int(np.argmax(draws))]

    def allocate(self, today: date | None = None, authorized_usd: float | None = None, target: str = "all",
                 max_active: int = MAX_ACTIVE, seed: int = 0) -> dict:
        buckets: dict = {}
        cands = []
        for n in self.nodes.values():
            v = self.gate(n, today, authorized_usd)
            if v == "ELIGIBLE" and self.transferability(n, target) <= 0:
                v = "OFF_TARGET"
            if v == "PARENT_KILLED":
                n.status, n.graveyard_reason = "CENSORED_BLOCKED", "PARENT_KILLED"
            buckets.setdefault(v, []).append(n.id)
            if v == "ELIGIBLE" and not n.active:
                dv = self.decision_value(n, target)
                c = self.cost_effective(n, today)
                cands.append({"id": n.id, "hw": n.hardware_target, "kind": n.node_kind, "mandatory": n.mandatory,
                              "value": dv["value"], "cost": c, "net": dv["value"] - c,
                              "score": dv["value"] / c, "evsi": dv["evsi"], "eig": dv["eig"],
                              "unlocks": dv["unlocks"], "decision": n.decision_changed,
                              "threshold": n.threshold, "dedupe": n.dedupe_key or "|".join(n.signature)})
        cands.sort(key=lambda r: (not r["mandatory"], -r["score"], r["id"]))
        active = [n for n in self.nodes.values() if n.active]
        seen = {n.dedupe_key or "|".join(n.signature) for n in active}
        slots = max(max_active - len(active), 0)
        dispatch, idle, dups = [], [], []
        for r in cands:
            if r["dedupe"] in seen:
                dups.append(r["id"])
                continue
            if not (r["mandatory"] or r["net"] > 0):
                idle.append(r["id"])        # do-nothing beats it at current prices
                continue
            if len(dispatch) >= slots:
                r["queued"] = True
                idle.append(r["id"])
                continue
            seen.add(r["dedupe"])
            r["arm"] = self.ts_arm(self.nodes[r["id"]], seed)
            dispatch.append(r)
        return {"dispatch": dispatch, "buckets": buckets, "idle": idle, "duplicates": dups,
                "active": [n.id for n in active], "candidates": cands}

    def tick(self, dry_run: bool = True, today: date | None = None, authorized_usd: float | None = None,
             seed: int = 0, max_active: int = MAX_ACTIVE) -> tuple[str, str, dict]:
        """One scheduling round. Returns (report, council brief or "", allocation). Mutates only when not dry_run."""
        today = today or _today()
        al = self.allocate(today, authorized_usd, seed=seed, max_active=max_active)
        B = al["buckets"]
        disc = [f"{d['platform']}x{d['mult']:g} through {d['through']}" for d in self.pricing.credit_discounts]
        L = [f"meta_allocator tick {'(dry-run)' if dry_run else ''} today={today.isoformat()} "
             f"discounts={disc or 'none'}", "", "GOVERNORS"]
        aa = self.aa_gate_passed()
        L.append(f"  A/A noise gate (<{AA_GATE_PCT:g}% half-width): {'PASS' if aa else 'NOT YET'}"
                 + (f" -> research nodes with noise>{AA_GATE_PCT:g}% held: {len(B.get('AA_GATED', []))}" if not aa else ""))
        states: dict = {}
        for g in self.graveyard.values():
            st = g.get("state", "MEASURED_NULL")
            states[st] = states.get(st, 0) + 1
        L.append(f"  graveyard: {len(self.graveyard)} locked " + str(dict(sorted(states.items()))))
        reviewed = self.meta.get("stalls_reviewed", {})
        stalled = [n for n in self.nodes.values() if n.stalls > reviewed.get(n.id, 0)]
        glob = self.consecutive_nonkeep >= COUNCIL_STALL_N
        L.append(f"  stall: global non-keeps={self.consecutive_nonkeep} (fire at {COUNCIL_STALL_N}); "
                 f"per-node held={[n.id for n in stalled] or 'none'}")
        L.append(f"  duplicates suppressed: {al['duplicates'] or 'none'}")
        q = [f"{k} {v.get('quota_used', 0)}/{v['quota']}" for k, v in sorted(self.hardware.items()) if "quota" in v]
        L.append(f"  quota: {', '.join(q) or 'none'}; blocked={B.get('QUOTA_BLOCKED', []) or 'none'}")
        L.append(f"  active cards: {len(al['active'])}/{max_active} {al['active'] or ''}")
        L += ["", f"DISPATCH (next <= {max_active})"]
        if not al["dispatch"]:
            L.append("  none: do-nothing wins at current shadow prices")
        for i, r in enumerate(al["dispatch"], 1):
            L.append(f"  {i}. {r['id']} [{r['hw']}, {r['kind']}{', mandatory' if r['mandatory'] else ''}] "
                     f"value=${r['value']:.1f} cost=${r['cost']:.2f} score={r['score']:.2f}"
                     + (f" arm={r['arm']}" if r.get("arm") else ""))
            L.append(f"     decision: {r['decision']} | threshold: {r['threshold']}")
        for key, title in (("NEEDS_RUNNER", "NEEDS_RUNNER (build the runner before it can be scored)"),
                           ("OWNER_BLOCKED", "OWNER_BLOCKED (standing owner asks; not overridden)"),
                           ("AA_GATED", "AA_GATED (wait for the A/A noise floor)"),
                           ("NEEDS_SPEND_AUTH", "NEEDS_SPEND_AUTH (credit spend needs owner OK)"),
                           ("NO_DECISION", "NO_DECISION (missing decision_changed/threshold)"),
                           ("STALL_HOLD", "STALL_HOLD (council must review)")):
            ids = B.get(key, [])
            if not ids:
                continue
            L += ["", title]
            for nid in ids:
                n = self.nodes[nid]
                extra = n.owner_block if key == "OWNER_BLOCKED" else (
                    f"${n.cost_usd_est:.2f}" if key == "NEEDS_SPEND_AUTH" else n.threshold or n.falsifier)
                L.append(f"  - {nid} [{n.hardware_target}]: {extra}")
        if B.get("DEFER"):
            L += ["", "DEFER (reopen gates)"]
            L += [f"  - {nid}: {self.nodes[nid].reopen_gate or 'n/a'}" for nid in B["DEFER"]]
        if al["idle"]:
            L += ["", f"IDLE / QUEUED (eligible, not dispatched): {', '.join(al['idle'])}"]
        brief = ""
        if glob or stalled:
            brief = self.council_trigger_brief(stalled, glob, al)
            L += ["", "COUNCIL TRIGGER FIRED (brief returned)"]
        if not dry_run:
            for r in al["dispatch"]:
                self.nodes[r["id"]].active = True
        return "\n".join(L), brief, al

    def council_trigger_brief(self, stalled: list, glob: bool, al: dict) -> str:
        L = ["# Council trigger brief", ""]
        if glob:
            L.append(f"- Global stall: {self.consecutive_nonkeep} consecutive non-keeps (>= {COUNCIL_STALL_N}).")
        for n in stalled:
            step = ("COUNCIL_REVIEW" if n.stalls == 1 else "FRESH_PROFILING" if n.stalls == 2
                    else "RETARGET_OR_RECORD_MEASURED_NULL")
            L.append(f"- `{n.id}` stall #{n.stalls} ({n.nonkeep_streak} non-keeps): **{step}**. "
                     f"Falsifier: {n.falsifier or 'n/a'}. Arms: {n.arm_stats or 'none'}.")
        L += ["", "## Seats"] + [f"- {s}" for s in self.meta.get("council_seats", DEFAULT_COUNCIL_SEATS)]
        L += ["", "## Invalid procedures (reject on sight)"] + [f"- {p}" for p in INVALID_PROCEDURES]
        L += ["", "## Current dispatch", ""] + [f"- {r['id']}" for r in al["dispatch"]] + [""]
        return "\n".join(L)

    def eligible(self, target: str) -> list:
        out = []
        for n in self.nodes.values():
            if n.status not in ("OPEN", "EXPLORE"):
                continue
            if self._parent_killed(n):
                n.status, n.graveyard_reason = "CENSORED_BLOCKED", "PARENT_KILLED"
                continue
            if self.transferability(n, target) > 0:
                out.append(n)
        return out

    def abab_terms(self, n: HypothesisNode, target: str) -> dict:
        """ABAB = EIG x E[max(theta,0)] x decision-change x transfer / shadow cost."""
        sd = math.sqrt(n.var)
        eig = 0.5 * math.log1p(n.var / paired_sigma(n.noise_pct) ** 2)
        z = n.mu / sd
        impact = max(n.mu * _Phi(z) + sd * _phi(z), 0.01)
        p = 0.5 * (1 + math.erf((n.mu - KEEP_LOG) / (sd * math.sqrt(2))))
        dec = max(4 * p * (1 - p), 0.05)
        xfer = self.transferability(n, target)
        if any(self.nodes.get(q) is not None and self.nodes[q].status != "PROMOTE"
               for q in n.parent_ids if q not in self.graveyard):
            xfer *= DEPENDENCY_DISCOUNT
        cost = self.cost_effective(n)
        return {"eig": eig, "impact": impact, "decision_change": dec, "xfer": xfer, "cost": cost,
                "abab": eig * impact * dec * xfer / cost}

    def rank(self, budget_usd: float = 60.0, target: str = "all", draws: int = 2000, seed: int = 0) -> list:
        nodes = self.eligible(target)
        if not nodes:
            return []
        terms = [self.abab_terms(n, target) for n in nodes]
        mu = np.array([n.mu for n in nodes])
        sd = np.sqrt([n.var for n in nodes])
        info = np.array([t["eig"] * t["decision_change"] * t["xfer"] / t["cost"] for t in terms])
        rng = np.random.default_rng(seed)
        theta = rng.normal(mu, sd, size=(draws, len(nodes)))
        score = info[None, :] * np.logaddexp(0.0, theta)       # softplus(theta) > 0: no zero ties
        share = np.bincount(score.argmax(axis=1), minlength=len(nodes)) / draws
        amax = max(t["abab"] for t in terms)
        rows = []
        for n, t, sh in zip(nodes, terms, share):
            r = t["abab"] / amax
            n.abab_grade = "A" if r >= 0.5 else "B" if r >= 0.2 else "C" if r >= 0.05 else "D"
            rows.append({"id": n.id, "lane": n.lane, "hw": n.hardware_target, "status": n.status,
                         "ts_share": float(sh), "grade": n.abab_grade, "headroom": n.headroom_ratio,
                         "mu": n.mu, "sd": math.sqrt(n.var), "e": n.e_value, **t,
                         "cost_usd": n.cost_usd_est, "hours": n.wall_hours_est})
        rows.sort(key=lambda r: (-r["ts_share"], -r["abab"]))
        left = budget_usd
        for r in rows:
            r["funded"] = r["cost_usd"] <= left + 1e-9
            if r["funded"]:
                left -= r["cost_usd"]
        return rows

    def thompson_pick(self, target: str = "all", seed: int = 0) -> str:
        return self.rank(target=target, draws=1, seed=seed)[0]["id"]

    # ---- council
    def due_council_check(self) -> dict:
        reasons = []
        if self.consecutive_nonkeep >= COUNCIL_STALL_N:
            reasons.append(f"{self.consecutive_nonkeep} consecutive non-keeps (>= {COUNCIL_STALL_N})")
        if self.experiments_since_council >= COUNCIL_EVERY_N:
            reasons.append(f"{self.experiments_since_council} experiments since last council (>= {COUNCIL_EVERY_N})")
        above = [n.id for n in self.nodes.values() if n.current_measured_x > n.roofline_ceiling_x]
        if above:
            reasons.append(f"measured above roofline ceiling: {', '.join(above)}")
        return {"due": bool(reasons), "reasons": reasons}

    def council_brief(self, target: str = "all", budget_usd: float = 60.0) -> str:
        due = self.due_council_check()
        rows = self.rank(budget_usd=budget_usd, target=target)
        L = ["# Meta-allocator council brief", "",
             f"Due: **{'yes' if due['due'] else 'no'}**: {'; '.join(due['reasons']) or 'no trigger'}",
             "", "## Seats"] + [f"- {s}" for s in self.meta.get("council_seats", DEFAULT_COUNCIL_SEATS)]
        L += ["", f"## Top allocations (target={target}, budget=${budget_usd:.0f})", "",
              "| id | lane | hw | TS share | ABAB | grade | cost $ | funded |", "|---|---|---|---:|---:|---|---:|---|"]
        for r in rows[:8]:
            L.append(f"| {r['id']} | {r['lane']} | {r['hw']} | {r['ts_share']:.3f} | {r['abab']:.4f} | "
                     f"{r['grade']} | {r['cost_usd']:.2f} | {'yes' if r['funded'] else 'no'} |")
        L += ["", "## Graveyard (re-proposal needs a logged falsifier-breaking change)", ""]
        L += [f"- `{g}`: {v['reason']}" + (f" (re-proposed {len(v['reproposals'])}x)" if v["reproposals"] else "")
              for g, v in self.graveyard.items()]
        stalled = [n.id for n in self.nodes.values() if n.status == "EXPLORE" and n.n_obs >= 3
                   and abs(math.log(max(n.e_value, 1e-12))) < 0.5]
        L += ["", "## Stalled (n>=3, |log e| < 0.5)", "", "- " + (", ".join(stalled) or "none"), ""]
        return "\n".join(L)

    def mark_council_done(self, note: str = "") -> None:
        self.council_log.append({"ts": time.time(), "note": note, "experiments": self.experiments_since_council})
        self.experiments_since_council = 0
        self.consecutive_nonkeep = 0

    # ---- persistence and config
    def to_json(self) -> dict:
        return {"pricing": dataclasses.asdict(self.pricing), "lanes": self.lanes, "hardware": self.hardware,
                "graveyard": self.graveyard, "nodes": {k: dataclasses.asdict(v) for k, v in self.nodes.items()},
                "experiments_since_council": self.experiments_since_council,
                "consecutive_nonkeep": self.consecutive_nonkeep, "council_log": self.council_log,
                "provenance": self.provenance, "meta": self.meta}

    @classmethod
    def from_json(cls, d: dict) -> "MetaAllocator":
        m = cls(Pricing(**d.get("pricing", {})))
        m.lanes, m.hardware, m.graveyard = d["lanes"], d["hardware"], d["graveyard"]
        m.nodes = {k: HypothesisNode(**v) for k, v in d["nodes"].items()}
        m.experiments_since_council = d.get("experiments_since_council", 0)
        m.consecutive_nonkeep = d.get("consecutive_nonkeep", 0)
        m.council_log, m.provenance = d.get("council_log", []), d.get("provenance", {})
        m.meta = d.get("meta", {})
        return m

    @classmethod
    def from_config(cls, cfg: dict) -> "MetaAllocator":
        """Build from a problem config: {pricing, lanes, hardware, graveyard, nodes, meta}. Invalid input raises ValueError."""
        if not isinstance(cfg, dict) or not isinstance(cfg.get("nodes", []), list):
            raise ValueError("problem config must be an object with a `nodes` list")
        try:
            m = cls(Pricing(**cfg.get("pricing", {})))
            for lane, desc in cfg.get("lanes", {}).items():
                m.register_lane(lane, desc if isinstance(desc, str) else desc.get("description", ""))
            for hw, attrs in cfg.get("hardware", {}).items():
                attrs = dict(attrs)
                m.register_hardware(hw, attrs.pop("platform", "unknown"), **attrs)
            for g in cfg.get("graveyard", []):
                m.bury_signature(g["id"], g["lane"], g["mechanism_family"], g["hardware_target"], g["state"],
                                 g.get("reason", ""), g.get("evidence", ""))
            for nd in cfg.get("nodes", []):
                m.propose(node_from_dict(nd))
        except (TypeError, KeyError, AttributeError) as e:
            raise ValueError(f"invalid problem config: {type(e).__name__}: {e}") from e
        m.meta = dict(cfg.get("meta", {}))
        return m

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, separators=(",", ":"), sort_keys=True)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "MetaAllocator":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(json.load(f))


# ---------------------------------------------------------------- audit
def audit(m: MetaAllocator | None = None, trials: int = 10000) -> tuple[list, bool]:
    """Self-check of the statistical contract on throwaway nodes, plus a node listing for `m`."""
    L, ok = [], True

    def line(passed: bool, text: str) -> None:
        nonlocal ok
        ok &= passed
        L.append(f"[{'PASS' if passed else 'FAIL'}] {text}")

    mc = h0_monte_carlo(trials=trials, length=20, seed=1)
    line(mc["max_rate"] <= 0.05, f"H0 MC {trials}x20 @e>={E_THRESHOLD:.0f}: gaussian={mc['gaussian']:.4f} "
         f"t3={mc['student_t3']:.4f} rademacher={mc['rademacher']:.4f} (bound 0.05)")
    t = MetaAllocator()
    t.propose(HypothesisNode("probe", "x", "x", "hw", 2.0, 1.0, quality_floor=0.95))
    for i in range(7):
        t.ingest(ReceiptV2(f"p{i}", node_id="probe", speedup_ratio=1.02, baseline_aa_noise_pct=29.5, verified=True))
    line(t.nodes["probe"].status != "PROMOTE",
         f"7x +2% @29.5% noise -> {t.nodes['probe'].status}, e={t.nodes['probe'].e_value:.3f}")
    t.propose(HypothesisNode("q", "x", "y", "hw", 4.0, 1.0, quality_floor=0.95))
    res = t.ingest(ReceiptV2("q1", node_id="q", speedup_ratio=3.0, quality_baseline=0.97, quality_candidate=0.50,
                             baseline_aa_noise_pct=1.0, verified=True))
    line(res == "QUALITY_FAIL" and t.nodes["q"].mu < 0, f"3x gain, quality 0.97->0.50 -> {res}, mu={t.nodes['q'].mu:+.2f}")
    t.propose(HypothesisNode("c", "x", "z", "hw", 2.0, 1.0))
    before = (t.nodes["c"].mu, t.nodes["c"].var, list(t.nodes["c"].e_promote))
    for i in range(3):
        t.ingest(ReceiptV2(f"c{i}", node_id="c", status="preempted", verified=True))
    line((t.nodes["c"].mu, t.nodes["c"].var, t.nodes["c"].e_promote) == before and t.nodes["c"].status == "EXPLORE",
         "3x preemption leaves the posterior and e-values untouched")
    if m is not None:
        L += ["", "Nodes:"]
        for n in sorted(m.nodes.values(), key=lambda n: (n.status, n.id)):
            flags = []
            if n.current_measured_x > n.roofline_ceiling_x:
                flags.append("ABOVE_CEILING")
            if n.headroom_ratio < 1 / 0.85:
                flags.append("NEAR_ROOFLINE(>=85%)")
            if n.noise_pct > 5:
                flags.append(f"AA_NOISE {n.noise_pct}%>5%")
            L.append(f"  {n.status:16s} {n.id:30s} lane={n.lane:18s} hw={n.hardware_target:12s} "
                     f"headroom={n.headroom_ratio:6.2f} mu={n.mu:+.3f} e={n.e_value:.2f} {' '.join(flags)}")
        L += ["", f"Lanes ({len(m.lanes)}): {', '.join(sorted(m.lanes))}",
              f"Hardware ({len(m.hardware)}): " + ", ".join(f"{k}[{v['platform']}]" for k, v in sorted(m.hardware.items())),
              f"Graveyard ({len(m.graveyard)}): " + "; ".join(f"{k}: {v['reason']}" for k, v in m.graveyard.items()),
              f"e-BH promotions @alpha=.05: {ebh({k: n.e_value for k, n in m.nodes.items()}) or 'none'}",
              f"Council: {m.due_council_check()}"]
    return L, bool(ok)
