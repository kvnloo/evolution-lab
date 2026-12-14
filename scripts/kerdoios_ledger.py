"""Render LEDGER.md for the Kerdoios shadow run from measured files only (no typed numbers).

Usage: kerdoios_ledger.py OUT.md SUMMARY.json FREEZE.json FRONTIER0.jsonl SLM0.jsonl [SPEND_NOTE]
"""
import collections
import json
import sys

out, summ, frz, fr0, slm0 = sys.argv[1:6]
spend = sys.argv[6] if len(sys.argv) > 6 else "see card comment"
S = json.load(open(summ))
F = json.load(open(frz))
fr = [json.loads(l) for l in open(fr0) if l.strip()]
slm = [json.loads(l) for l in open(slm0) if l.strip()]
g = S["gate"]
fin = collections.Counter(str(r["finish"]) for r in fr)
sfin = collections.Counter(str(r["finish"]) for r in slm)
est = sum(1 for r in fr if r.get("tokens_estimated"))
models = sorted({str(r.get("model_returned")) for r in fr})
t = S["totals"]
verdict = ("CONTINUE-GATE PASSED" if g["continue_gate"] else "NO-GO: continue gate failed")
lines = [
    "# Kerdoios task-level shadow routing (Astra T2 #1) - LEDGER", "",
    f"Verdict: **{verdict}**. Promotion denominator met: **{g['promotion_denominator_met']}** "
    f"({g['offloads_independent_groups']} independent offloads vs {g['min_offloads']} required). Shadow only; no routes flipped.", "",
    "## Frozen design (prereg.json on GCS, written before scoring)",
    f"- Units: {S['n_total_units']} (MBPP-sanitized + HumanEval); splits {S['splits']}; test = {S['n_test_units']} units in {S['n_test_groups']} dedup groups.",
    "- Group = near-duplicate prompt cluster. This corpus has no session/repo field, so session/repo grouping is NOT tested here.",
    f"- Model: Qwen2.5-Coder-1.5B-Instruct Q4_K_M GGUF, sha256 matches Hub LFS oid ({F['model_hash_match']}). CPU only, e2-standard-8.",
    f"- Frontier proxy: {', '.join(models)} via the free route, priced at the notional card ($3/$15 per Mtok in/out). Real frontier spend $0. It is not a production frontier model.",
    f"- Frontier finish reasons: {dict(fin)}; token counts estimated for {est} rows. Failed/empty frontier calls count as frontier fails.",
    f"- SLM finish reasons: {dict(sfin)}.",
    f"- tau selected on VAL only (zero val drops vs F): tau_skip={S['tau_skip']}, tau_slm={S['tau_slm']}. Test read once.", "",
    "## Test result (paired, same units, all tiers measured)",
    "| arm | notional cost USD | hidden-verdict passes | critical drops vs F |", "|---|---|---|---|",
] + [f"| {a} | {t[a]['cost']:.4f} | {t[a]['pass']} | {t[a]['drops']} |" for a in "FAB"] + [
    "",
    f"- B vs A savings: {g['B_vs_A']['point_pct']:.2f}% (95% CI {g['B_vs_A']['lo95_pct']:.2f} to {g['B_vs_A']['hi95_pct']:.2f}, {g['B_vs_A']['clusters']} clusters). Gate needs point >= 10%, LB > 0, zero drops.",
    f"- A vs F savings: {g['A_vs_F']['point_pct']:.2f}% (CI {g['A_vs_F']['lo95_pct']:.2f} to {g['A_vs_F']['hi95_pct']:.2f}). B vs F: {g['B_vs_F']['point_pct']:.2f}% (CI {g['B_vs_F']['lo95_pct']:.2f} to {g['B_vs_F']['hi95_pct']:.2f}).",
    f"- Arm B routes on test: {S['routes_B']}. Offloads (accepted SLM answers): {g['offloads_total']}; independent groups: {g['offloads_independent_groups']}.",
    f"- Avoidable bucket (SLM correct and visible-verified, oracle): {S['avoidable_bucket_slm_correct_and_visible_ok']} of {S['n_test_units']}. SLM passed the cheap verifier but failed hidden tests: {S['slm_visible_pass_but_hidden_fail_on_test']}. Frontier-fail units: {S['frontier_fail_units_test']}.",
    f"- Zero observed drops upper 95% risk bound (rule of three): {g['upper95_drop_risk_if_zero']}.",
    f"- A/A (40 seeded val units, rep0 vs rep1): {S['aa']}.",
    f"- ReceiptV2 binding gate (same input_sha, F verdict, route, cost parts, billed escalations): violations = {S['bind_violations']}.", "",
    "## Phase 2 (L4)", "Not launched. The SLM is a CPU GGUF, and the continue gate result above decides any follow-up. No GPU spend.", "",
    f"## Spend\n{spend}", "",
    "## Limits",
    "- Public benchmarks; the frontier proxy may have memorised them. MBPP visible assert is a subset of hidden tests.",
    "- One SLM and one frontier proxy, one greedy rep per unit. Offload counts here are far below 299, so no promotion claim is possible whatever the savings.",
    "- Cost for the SLM/verifier is wall seconds x e2-standard-8 list price (inferred), measured serially on one VM.",
]
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
