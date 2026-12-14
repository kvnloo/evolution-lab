"""Kerdoios task-level shadow routing: ridge/rules vs ridge/rules + SLM on independently verified tasks.

Shadow only. Nothing here changes a production route. Every unit is measured on all tiers (frontier proxy,
local SLM, visible verifier, hidden verifier), then routing policies are replayed counterfactually, so no
outcome is assumed.

Data shapes
  Unit      {uid, source, prompt, visible, group, split, input_sha}      (public; hidden tests never leave the VM)
  Measure   {uid, f_pass, f_cost, slm_pass, slm_vis, slm_cost, ver_cost}  (one per unit; all tiers measured)
  Arm rows  one ReceiptV2 per (arm, unit); both arms bind the same input_sha, F verdict, route, cost parts.

Arms
  F  frontier always (reference)
  A  ridge/rules: skip a unit when P(frontier pass) < tau_skip, else frontier
  B  A + SLM tier: SLM first when P(slm accepted and correct) >= tau_slm; accept iff the cheap visible
     verifier passes, else escalate to frontier (SLM + verifier + frontier all billed)

Stdlib + numpy. Subcommands run on the CPU VM: freeze | slm | score | replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from evolution_lab.receipt_v2 import ReceiptV2, seal

SEED = 20261213
SPLIT_CUTS = (25, 45)                    # hash%100: <25 train, <45 val, else test
DUP_JACCARD = 0.8
RIDGE_LAMBDA = 10.0
FEAT_DIM = 512
PRICE_IN, PRICE_OUT = 3.0, 15.0          # USD / Mtok notional frontier price card (preregistered)
VM_USD_PER_HOUR = 0.2681                 # e2-standard-8 us-east1 on-demand list price [inferred]
TAU_GRID = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]
MIN_SAVINGS_PCT = 10.0
MIN_OFFLOADS = 299                       # rule-of-three: 0 drops in n -> upper 95% bound 3/n <= 1% at n=299
BOOT = 4000
PROBLEM = "kerdoios-task-shadow"
NODE = "kerdoios-t2-task-shadow"


# ---------------------------------------------------------------- units
def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def toks(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def group_ids(prompts: list[str]) -> list[int]:
    """Union-find over near-duplicate prompts (token-set Jaccard >= DUP_JACCARD). Returns the root per unit."""
    sets = [set(toks(p)) for p in prompts]
    par = list(range(len(sets)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            if a and b and len(a & b) / len(a | b) >= DUP_JACCARD:
                par[find(j)] = find(i)
    return [find(i) for i in range(len(sets))]


def split_of(group: str) -> str:
    h = int(sha(f"{SEED}:{group}")[:8], 16) % 100
    return "train" if h < SPLIT_CUTS[0] else "val" if h < SPLIT_CUTS[1] else "test"


def make_units(raw: list[dict]) -> list[dict]:
    """raw: {uid, source, prompt, visible, ...private}. Adds group, split, input_sha."""
    g = group_ids([r["prompt"] for r in raw])
    out = []
    for r, root in zip(raw, g):
        grp = raw[root]["uid"]
        out.append({**r, "group": grp, "split": split_of(grp),
                    "input_sha": sha(r["prompt"] + "\x00" + (r.get("visible") or ""))})
    return out


def task_prompt(u: dict) -> str:
    vis = f"\nExample test:\n{u['visible']}\n" if u.get("visible") else "\n"
    return ("Write the complete Python solution, including any helper functions and imports it needs. "
            "Reply with exactly one ```python code block and nothing else.\n\nTask:\n" + u["prompt"] + vis)


# ---------------------------------------------------------------- ridge
def features(units: list[dict]) -> np.ndarray:
    X = np.zeros((len(units), FEAT_DIM + 3))
    for i, u in enumerate(units):
        t = toks(u["prompt"])
        for a in t + [f"{x}_{y}" for x, y in zip(t, t[1:])]:
            X[i, int(sha(a)[:8], 16) % FEAT_DIM] += 1.0
        n = X[i, :FEAT_DIM].sum()
        if n:
            X[i, :FEAT_DIM] /= n
        X[i, FEAT_DIM] = math.log1p(len(u["prompt"]))
        X[i, FEAT_DIM + 1] = 1.0 if u["source"] == "humaneval" else 0.0
        X[i, FEAT_DIM + 2] = 1.0                       # bias (penalised like the rest; lambda is small)
    return X


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = RIDGE_LAMBDA) -> np.ndarray:
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def ridge_pred(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.clip(X @ w, 0.0, 1.0)


# ---------------------------------------------------------------- policies
def cost_f(m: dict) -> float:
    return m["f_cost"]


def run_arm(arm: str, m: dict, p_f: float, p_slm: float, tau_skip: float, tau_slm: float) -> dict:
    """One unit through one arm. Returns route, verdict and every cost part (escalations billed)."""
    parts = {"frontier": 0.0, "slm": 0.0, "verifier": 0.0}
    if arm == "F":
        route, ok = "frontier", m["f_pass"]
        parts["frontier"] = m["f_cost"]
    elif p_f < tau_skip:                                   # arm A and B share the skip rule
        route, ok = "skip", False
    elif arm == "B" and p_slm >= tau_slm:
        parts["slm"], parts["verifier"] = m["slm_cost"], m["ver_cost"]
        if m["slm_vis"]:
            route, ok = "slm", m["slm_pass"]
        else:
            route, ok = "slm_escalated", m["f_pass"]
            parts["frontier"] = m["f_cost"]
    else:
        route, ok = "frontier", m["f_pass"]
        parts["frontier"] = m["f_cost"]
    return {"arm": arm, "route": route, "pass": bool(ok), "parts": parts, "cost": sum(parts.values())}


def replay(ms: list[dict], p_f, p_slm, tau_skip, tau_slm) -> dict:
    rows = {a: [run_arm(a, m, pf, ps, tau_skip, tau_slm) for m, pf, ps in zip(ms, p_f, p_slm)] for a in "FAB"}
    return rows


def totals(rows: dict, ms: list[dict]) -> dict:
    f = rows["F"]
    out = {}
    for a, rs in rows.items():
        out[a] = {"cost": sum(r["cost"] for r in rs),
                  "drops": sum(1 for r, x in zip(rs, f) if x["pass"] and not r["pass"]),
                  "pass": sum(r["pass"] for r in rs)}
    return out


def choose_taus(ms, p_f, p_slm) -> tuple[float, float, dict]:
    """Frozen selection rule on VAL only: minimise cost subject to zero drops vs F; ties -> highest tau."""
    best_skip = (0.0, float("inf"))
    for ts in TAU_GRID:
        r = replay(ms, p_f, p_slm, ts, 2.0)
        t = totals(r, ms)["A"]
        if t["drops"] == 0 and t["cost"] <= best_skip[1] + 1e-12:
            best_skip = (ts, t["cost"])
    tau_skip = best_skip[0]
    best = (2.0, float("inf"))
    for tb in TAU_GRID + [2.0]:
        r = replay(ms, p_f, p_slm, tau_skip, tb)
        t = totals(r, ms)["B"]
        if t["drops"] == 0 and t["cost"] <= best[1] + 1e-12:
            best = (tb, t["cost"])
    return tau_skip, best[0], {"val_cost_A": best_skip[1], "val_cost_B": best[1]}


def boot_savings(groups: list[str], num: list[float], den: list[float], seed: int = SEED, b: int = BOOT) -> dict:
    """Cluster bootstrap of 1 - sum(num)/sum(den) (percent), clusters = dedup groups."""
    idx: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        idx.setdefault(g, []).append(i)
    keys = sorted(idx)
    gn = np.array([sum(num[i] for i in idx[k]) for k in keys])
    gd = np.array([sum(den[i] for i in idx[k]) for k in keys])
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(b):
        s = rng.integers(0, len(keys), len(keys))
        d = gd[s].sum()
        pts.append(100.0 * (1.0 - gn[s].sum() / d) if d > 0 else 0.0)
    d0 = gd.sum()
    point = 100.0 * (1.0 - gn.sum() / d0) if d0 > 0 else 0.0
    return {"point_pct": point, "lo95_pct": float(np.percentile(pts, 2.5)), "hi95_pct": float(np.percentile(pts, 97.5)),
            "clusters": len(keys)}


def verdict(ms_test, groups, rows, tot) -> dict:
    sav_ab = boot_savings(groups, [r["cost"] for r in rows["B"]], [r["cost"] for r in rows["A"]])
    sav_af = boot_savings(groups, [r["cost"] for r in rows["A"]], [r["cost"] for r in rows["F"]])
    sav_bf = boot_savings(groups, [r["cost"] for r in rows["B"]], [r["cost"] for r in rows["F"]])
    offl = [(g, r) for g, r in zip(groups, rows["B"]) if r["route"] == "slm"]
    offl_groups = len({g for g, _ in offl})
    zero_drops = tot["B"]["drops"] == 0
    cont = sav_ab["point_pct"] >= MIN_SAVINGS_PCT and sav_ab["lo95_pct"] > 0 and zero_drops
    n = offl_groups
    return {"B_vs_A": sav_ab, "A_vs_F": sav_af, "B_vs_F": sav_bf, "critical_drops_B": tot["B"]["drops"],
            "critical_drops_A": tot["A"]["drops"], "offloads_total": len(offl), "offloads_independent_groups": n,
            "continue_gate": bool(cont),
            "promotion_denominator_met": bool(cont and n >= MIN_OFFLOADS), "min_offloads": MIN_OFFLOADS,
            "upper95_drop_risk_if_zero": (3.0 / n if n else None)}


# ---------------------------------------------------------------- receipts + binding gate
def receipts(units, ms, rows, split, *, aa_noise_pct, hw="e2-standard-8", zone="", code_sha="") -> list[ReceiptV2]:
    out = []
    for i, (u, m) in enumerate(zip(units, ms)):
        f = rows["F"][i]
        for a in "AB":
            r = rows[a][i]
            out.append(seal(ReceiptV2(
                receipt_id=f"kerdoios-t2:{a}:{u['uid']}", node_id=NODE, problem=PROBLEM, recipe_id=f"arm-{a}",
                model_tier=r["route"], hardware_sku=hw, zone=zone,
                wall_sec=m["slm_wall"] * (r["parts"]["slm"] > 0) + m["f_wall"] * (r["parts"]["frontier"] > 0),
                cost_usd=r["cost"], baseline_metric=f["cost"], best_metric=r["cost"], higher_is_better=False,
                speedup_ratio=(f["cost"] / r["cost"]) if r["cost"] > 0 else 0.0, metric_unit="usd_notional",
                verified=True, status="ok", baseline_aa_noise_pct=aa_noise_pct,
                quality_baseline=1.0 if f["pass"] else 0.0, quality_candidate=1.0 if r["pass"] else 0.0,
                extra={"arm": a, "uid": u["uid"], "split": split[i], "group": u["group"], "input_sha": u["input_sha"],
                       "route": r["route"], "task_verdict": r["pass"], "f_verdict": f["pass"],
                       "costs": r["parts"], "code_sha": code_sha})))
    return out


def bind_check(rs: list[ReceiptV2]) -> list[str]:
    """Both arms must bind the same input, F verdict, task verdict key, route and cost parts. Returns violations."""
    bad, by = [], {}
    for r in rs:
        by.setdefault(r.extra["uid"], {})[r.extra["arm"]] = r
    for uid, d in by.items():
        if set(d) != {"A", "B"}:
            bad.append(f"{uid}:arm_missing")
            continue
        a, b = d["A"].extra, d["B"].extra
        if a["input_sha"] != b["input_sha"]:
            bad.append(f"{uid}:input_sha")
        if a["f_verdict"] != b["f_verdict"]:
            bad.append(f"{uid}:f_verdict")
        for x in (d["A"], d["B"]):
            e = x.extra
            if not isinstance(e.get("task_verdict"), bool) or not e.get("route") or set(e["costs"]) != {"frontier", "slm", "verifier"}:
                bad.append(f"{uid}:{e['arm']}:unbound_fields")
            if abs(sum(e["costs"].values()) - x.cost_usd) > 1e-12:
                bad.append(f"{uid}:{e['arm']}:cost_sum")
            if e["route"] == "slm_escalated" and e["costs"]["frontier"] <= 0:
                bad.append(f"{uid}:{e['arm']}:escalation_unbilled")
            if not x.verified or x.baseline_aa_noise_pct is None:
                bad.append(f"{uid}:{e['arm']}:unverified_or_no_aa")
    return bad


# ---------------------------------------------------------------- sandboxed execution (VM)
def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return (m.group(1) if m else (text or "")).strip()


def _preamble(u: dict) -> str:
    if u["source"] == "humaneval":
        return "\n".join(l for l in u["prompt"].splitlines() if re.match(r"\s*(import|from)\s", l)) + "\n"
    return (u.get("test_imports") or "") + "\n"


def run_py(code: str, timeout: float = 10.0) -> tuple[bool, float]:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        with open(p, "w") as fh:
            fh.write(code)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=timeout)
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
    return ok, time.time() - t0


def hidden_verdict(u: dict, cand: str) -> tuple[bool, float]:
    c = extract_code(cand)
    if u["source"] == "humaneval":
        return run_py(_preamble(u) + c + "\n" + u["hidden"] + f"\ncheck({u['entry_point']})\n")
    return run_py(_preamble(u) + c + "\n" + "\n".join(u["hidden"]) + "\n")


def visible_verdict(u: dict, cand: str) -> tuple[bool, float]:
    """Cheap verifier available at routing time: MBPP example assert; HumanEval docstring examples."""
    c = extract_code(cand)
    if u["source"] == "humaneval":
        code = (_preamble(u) + c + "\nimport doctest, sys\nns = dict(globals())\n"
                f"t = doctest.DocTestParser().get_doctest({u['prompt']!r}, ns, 'v', None, 0)\n"
                "r = doctest.DocTestRunner(verbose=False)\nres = r.run(t, out=lambda s: None)\n"
                f"callable(ns.get({u['entry_point']!r})) or sys.exit(1)\nsys.exit(1 if res.failed else 0)\n")
    else:
        code = _preamble(u) + c + "\n" + u["visible"] + "\n"
    return run_py(code)


# ---------------------------------------------------------------- CLI helpers
def _jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _wjl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")


def cmd_slm(a):
    from llama_cpp import Llama
    units = _jl(a.units_private)
    if a.uids:
        keep = set(open(a.uids).read().split())
        units = [u for u in units if u["uid"] in keep]
    llm = Llama(model_path=a.model, n_ctx=3072, n_threads=a.threads, verbose=False)
    out = []
    for u in units:
        t0 = time.time()
        r = llm.create_chat_completion(messages=[{"role": "user", "content": task_prompt(u)}], temperature=0.0,
                                       max_tokens=a.max_tokens)
        out.append({"uid": u["uid"], "text": r["choices"][0]["message"]["content"], "wall": time.time() - t0,
                    "finish": r["choices"][0]["finish_reason"], "usage": r.get("usage", {}), "rep": a.rep})
    _wjl(a.out, out)


def cmd_score(a):
    """Score SLM and frontier outputs on visible + hidden verifiers. All tiers measured per unit."""
    units = {u["uid"]: u for u in _jl(a.units_private)}
    slm = {(r["uid"], r["rep"]): r for r in _jl(a.slm)}
    fr = {(r["uid"], r["rep"]): r for r in _jl(a.frontier)}
    rows = []
    for (uid, rep), r in sorted(fr.items()):
        u = units[uid]
        if r["finish"] == "infra_fail":                     # censored: no observation, never a fail
            rows.append({"uid": uid, "tier": "frontier", "rep": rep, "hidden_pass": None, "censored": True,
                         "tokens_in": 0, "tokens_out": 0, "wall": 0.0, "cost": 0.0})
            continue
        fp, fw = hidden_verdict(u, r["text"])      # finish=length / empty text -> real fail
        rows.append({"uid": uid, "tier": "frontier", "rep": rep, "hidden_pass": fp, "hidden_wall": fw,
                     "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "wall": r["wall"],
                     "cost": (r["tokens_in"] * PRICE_IN + r["tokens_out"] * PRICE_OUT) / 1e6})
    for (uid, rep), r in sorted(slm.items()):
        u = units[uid]
        vp, vw = visible_verdict(u, r["text"])
        hp, hw = hidden_verdict(u, r["text"])
        rows.append({"uid": uid, "tier": "slm", "rep": rep, "visible_pass": vp, "hidden_pass": hp,
                     "ver_wall": vw, "hidden_wall": hw, "wall": r["wall"], "finish": r["finish"],
                     "cost": r["wall"] * VM_USD_PER_HOUR / 3600.0, "ver_cost": vw * VM_USD_PER_HOUR / 3600.0})
    _wjl(a.out, rows)


def load_measures(units, scored):
    by = {}
    for r in scored:
        if r["rep"] == 0:
            by.setdefault(r["uid"], {})[r["tier"]] = r
    ms, keep = [], []
    for u in units:
        d = by.get(u["uid"], {})
        if "frontier" not in d or "slm" not in d or d["frontier"]["hidden_pass"] is None:
            continue
        f, s = d["frontier"], d["slm"]
        ms.append({"uid": u["uid"], "f_pass": f["hidden_pass"], "f_cost": f["cost"], "f_wall": f["wall"],
                   "slm_pass": s["hidden_pass"], "slm_vis": s["visible_pass"], "slm_cost": s["cost"],
                   "slm_wall": s["wall"], "ver_cost": s["ver_cost"]})
        keep.append(u)
    return keep, ms


def aa_flip_rate(scored) -> dict:
    out = {}
    for tier in ("frontier", "slm"):
        r0 = {r["uid"]: r["hidden_pass"] for r in scored if r["tier"] == tier and r["rep"] == 0 and r["hidden_pass"] is not None}
        r1 = {r["uid"]: r["hidden_pass"] for r in scored if r["tier"] == tier and r["rep"] == 1 and r["hidden_pass"] is not None}
        both = sorted(set(r0) & set(r1))
        flips = sum(r0[k] != r1[k] for k in both)
        out[tier] = {"n": len(both), "flips": flips, "flip_rate_pct": (100.0 * flips / len(both)) if both else None}
    return out


def cmd_replay(a):
    units = _jl(a.units_public)
    scored = _jl(a.scored)
    units, ms = load_measures(units, scored)
    X = features(units)
    sp = np.array([u["split"] for u in units])
    tr, va, te = (np.where(sp == s)[0] for s in ("train", "val", "test"))
    yf = np.array([float(m["f_pass"]) for m in ms])
    ys = np.array([float(m["slm_vis"] and m["slm_pass"]) for m in ms])      # accepted AND correct
    wf, ws = ridge_fit(X[tr], yf[tr]), ridge_fit(X[tr], ys[tr])
    pf, ps = ridge_pred(wf, X), ridge_pred(ws, X)
    tau_skip, tau_slm, valinfo = choose_taus([ms[i] for i in va], pf[va], ps[va])
    mt = [ms[i] for i in te]
    ut = [units[i] for i in te]
    rows = replay(mt, pf[te], ps[te], tau_skip, tau_slm)
    tot = totals(rows, mt)
    gr = [u["group"] for u in ut]
    aa = aa_flip_rate(scored)
    rates = [v["flip_rate_pct"] for v in aa.values() if v["flip_rate_pct"] is not None]
    noise = max(rates) if rates else None
    rc = receipts(ut, mt, rows, ["test"] * len(ut), aa_noise_pct=noise, zone=a.zone, code_sha=a.code_sha)
    bad = bind_check(rc)
    v = verdict(mt, gr, rows, tot)
    oracle_bucket = int(sum(1 for m in mt if m["slm_vis"] and m["slm_pass"]))
    summary = {"n_test_units": len(mt), "n_test_groups": len(set(gr)), "n_total_units": len(units),
               "splits": {s: int((sp == s).sum()) for s in ("train", "val", "test")},
               "tau_skip": tau_skip, "tau_slm": tau_slm, "val": valinfo, "totals": tot, "gate": v,
               "avoidable_bucket_slm_correct_and_visible_ok": oracle_bucket,
               "slm_visible_pass_but_hidden_fail_on_test": int(sum(1 for m in mt if m["slm_vis"] and not m["slm_pass"])),
               "frontier_fail_units_test": int(sum(1 for m in mt if not m["f_pass"])),
               "routes_B": {k: sum(1 for r in rows["B"] if r["route"] == k) for k in {r["route"] for r in rows["B"]}},
               "aa": aa, "bind_violations": bad, "ridge_lambda": RIDGE_LAMBDA, "seed": SEED}
    _wjl(a.receipts_out, [json.loads(json.dumps(__import__("dataclasses").asdict(r), default=str)) for r in rc])
    json.dump(summary, open(a.summary_out, "w"), indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1, sort_keys=True))
    if bad:
        sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kerdoios_shadow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slm")
    s.add_argument("--units-private", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=400)
    s.add_argument("--rep", type=int, default=0)
    s.add_argument("--uids", default="")
    s = sub.add_parser("score")
    for k in ("units-private", "slm", "frontier", "out"):
        s.add_argument(f"--{k}", required=True)
    s = sub.add_parser("replay")
    for k in ("units-public", "scored", "receipts-out", "summary-out"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--zone", default="")
    s.add_argument("--code-sha", default="")
    a = ap.parse_args(argv)
    {"slm": cmd_slm, "score": cmd_score, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
