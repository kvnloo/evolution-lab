"""C2 local step: cells.jsonl + scores.json (+ vram_probe.jsonl) -> ReceiptV2 JSONL + LEDGER.md.

python3 -m evolution_lab.c2_receipts DIR PREREG.json OUT_DIR SPEND_USD "SPEND_BASIS" ["DISCLOSURE text"]
DIR holds cells.jsonl, scores.json, vram_probe.jsonl (optional), unsupported_*.json (optional).
Row schema matches the C4 receipts: arm, block, env, gates, item, latency_s, metrics, note, peak_vram_mb,
schema=ReceiptV2, seed, slot, spend_usd, status, ts, wave. Spend is booked once in LEDGER.md, rows carry 0.0.
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def pp(scores: dict, kind: str, arm: str, metric: str, pid) -> float | None:
    a = scores.get(kind, {}).get(arm.replace("+", "_"), {}).get(metric)
    if not a or not a.get("per_prompt"):
        return None
    return a["per_prompt"].get(str(pid), a["per_prompt"].get(pid))


def arm_metric(scores, kind, arm, metric):
    a = scores.get(kind, {}).get(arm.replace("+", "_"), {}).get(metric)
    return a.get("mean") if a else None


def build(d: Path, pre: dict, env: dict):
    cells, scores, probes = jl(d / "cells.jsonl"), json.loads((d / "scores.json").read_text()), jl(d / "vram_probe.jsonl")
    g = pre["gates"]
    rows, ts = [], time.time()
    for c in cells:
        kind, arm = c["kind"], c["arm"]
        if c.get("status") != "ok":
            rows.append({"arm": arm, "block": None, "env": env, "gates": {}, "item": None, "latency_s": None, "metrics": {},
                         "note": c.get("error", ""), "peak_vram_mb": None, "schema": "ReceiptV2", "seed": None, "slot": None,
                         "spend_usd": 0.0, "status": "unsupported", "ts": ts, "wave": f"c2-{kind}"})
            continue
        pid = c["prompt_id"]
        m = {"latency_s": c["latency_s"]}
        gates = {"latency": c["latency_s"] <= g["p50_latency_ceiling_s"]}
        if kind == "image":
            for k in ("clip_vit_l14_cosine", "siglip_so400m_cosine", "image_reward", "lpips_alex_vs_base"):
                m[k] = pp(scores, kind, arm, k, pid)
            if m["clip_vit_l14_cosine"] is not None:
                gates["clip"] = m["clip_vit_l14_cosine"] >= g["clip_floor"]
            if m["lpips_alex_vs_base"] is not None and arm != "base":
                gates["lpips"] = m["lpips_alex_vs_base"] <= g["lpips_ceiling"]
        else:
            m["per_frame_lpips_alex_vs_base"] = pp(scores, kind, arm, "per_frame_lpips_alex_vs_base", pid)
            if m["per_frame_lpips_alex_vs_base"] is not None and arm != "base":
                gates["lpips"] = m["per_frame_lpips_alex_vs_base"] <= g["lpips_ceiling"]
        rows.append({"arm": arm, "block": c["block"], "env": env, "gates": gates, "item": str(pid), "latency_s": c["latency_s"],
                     "metrics": m, "note": c["order"], "peak_vram_mb": round(c["peak_alloc_gib_colocated"] * 1024, 1),
                     "schema": "ReceiptV2", "seed": c["seed"], "slot": c["pos"], "spend_usd": 0.0, "status": "ok", "ts": ts,
                     "wave": f"c2-{kind}"})
    for p in probes:
        rows.append({"arm": p["arm"], "block": None, "env": env, "gates": {"latency": p["latency_s"] <= g["p50_latency_ceiling_s"]},
                     "item": "vram_probe", "latency_s": p["latency_s"], "metrics": {"peak_reserved_gib": p["peak_reserved_gib"]},
                     "note": "isolated-process probe", "peak_vram_mb": round(p["peak_alloc_gib"] * 1024, 1), "schema": "ReceiptV2",
                     "seed": None, "slot": None, "spend_usd": 0.0, "status": "ok", "ts": ts, "wave": f"c2-{p['kind']}"})
    return rows, cells, scores, probes


def f(x, n=3):
    return "n/a" if x is None else f"{x:.{n}f}"


def ledger(pre, cells, scores, probes, spend, basis, note, env):
    g = pre["gates"]
    out = ["# Wave C2 LEDGER", "", f"Spend: ${spend} (cap ${g['spend_ceiling_usd']}). {basis}", "",
           f"Prereg sha256 (frozen before generation): `{scores.get('prereg_sha256')}`; weights manifest sha256: `{scores.get('weights_manifest_sha256')}`.",
           f"Env: {json.dumps(env, sort_keys=True)}", ""]
    for kind in ("image", "video"):
        ok = [c for c in cells if c["kind"] == kind and c.get("status") == "ok"]
        arms = [a for a in pre[kind]["arms"]]
        base_p50 = st.median([c["latency_s"] for c in ok if c["arm"] == "base"]) if any(c["arm"] == "base" for c in ok) else None
        out += [f"## {kind} ({pre[kind]['model']})", ""]
        if kind == "image":
            out += ["| arm | n cells | p50 s | speedup | peak VRAM GiB (isolated) | peak GiB (colocated) | CLIP | SigLIP | ImageReward | LPIPS vs base | gates |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        else:
            out += ["| arm | n cells | p50 s | speedup | peak VRAM GiB (isolated) | peak GiB (colocated) | per-frame LPIPS vs base | VBench subset mean | gates |", "|---|---|---|---|---|---|---|---|---|"]
        for arm in arms:
            cs = [c for c in ok if c["arm"] == arm]
            un = [c for c in cells if c["kind"] == kind and c["arm"] == arm and c.get("status") == "unsupported"]
            if not cs:
                out.append(f"| {arm} | 0 | UNSUPPORTED: {(un[0]['error'] if un else 'not run')[:120]} |" + " |" * (9 if kind == "image" else 7))
                continue
            p50 = st.median(c["latency_s"] for c in cs)
            sp = base_p50 / p50 if base_p50 else None
            iso = [p for p in probes if p["kind"] == kind and p["arm"] == arm]
            colo = max(c["peak_alloc_gib_colocated"] for c in cs)
            key = arm.replace("+", "_")
            gt = []
            gt.append(f"latency<={g['p50_latency_ceiling_s']}s: {'PASS' if p50 <= g['p50_latency_ceiling_s'] else 'FAIL'}")
            if kind == "image":
                clip, lp = arm_metric(scores, kind, arm, "clip_vit_l14_cosine"), arm_metric(scores, kind, arm, "lpips_alex_vs_base")
                if clip is not None:
                    gt.append(f"clip>={g['clip_floor']}: {'PASS' if clip >= g['clip_floor'] else 'FAIL'}")
                if arm != "base" and lp is not None:
                    gt.append(f"lpips<={g['lpips_ceiling']}: {'PASS' if lp <= g['lpips_ceiling'] else 'FAIL'}")
                out.append(f"| {arm} | {len(cs)} | {f(p50)} | {f(sp,2)}x | {f(iso[0]['peak_alloc_gib']) if iso else 'n/a'} | {f(colo)} | {f(clip)} | {f(arm_metric(scores, kind, arm, 'siglip_so400m_cosine'))} | {f(arm_metric(scores, kind, arm, 'image_reward'))} | {f(lp)} | {'; '.join(gt)} |")
            else:
                lp = arm_metric(scores, kind, arm, "per_frame_lpips_alex_vs_base")
                vb = scores.get(kind, {}).get(key, {}).get("vbench", {}).get("vbench_subset_mean")
                if arm != "base" and lp is not None:
                    gt.append(f"lpips<={g['lpips_ceiling']}: {'PASS' if lp <= g['lpips_ceiling'] else 'FAIL'}")
                if vb is not None:
                    gt.append(f"vbench_subset>={g['vbench_floor']}: {'PASS' if vb >= g['vbench_floor'] else 'FAIL'}")
                out.append(f"| {arm} | {len(cs)} | {f(p50)} | {f(sp,2)}x | {f(iso[0]['peak_alloc_gib']) if iso else 'n/a'} | {f(colo)} | {f(lp)} | {f(vb)} | {'; '.join(gt)} |")
        out.append("")
    out += ["## Not applicable / excluded (from prereg)", ""] + [f"- **{k}**: {v}" for k, v in pre["not_applicable"].items()] + [""]
    if scores.get("unavailable"):
        out += ["## Unavailable metrics (real errors, nothing imputed)", ""] + [f"- {k}: {v}" for k, v in scores["unavailable"].items()] + [""]
    out += ["## Disclosures", "", note, ""]
    return "\n".join(out)


def main(a):
    d, pre, outd = Path(a[0]), json.loads(Path(a[1]).read_text()), Path(a[2])
    spend, basis = a[3], a[4]
    note = a[5] if len(a) > 5 else ""
    env = json.loads((d / "env.json").read_text()) if (d / "env.json").exists() else {}
    rows, cells, scores, probes = build(d, pre, env)
    outd.mkdir(parents=True, exist_ok=True)
    (outd / "c2_receipts.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    (outd / "LEDGER.md").write_text(ledger(pre, cells, scores, probes, spend, basis, note, env))
    print(json.dumps({"rows": len(rows), "out": str(outd)}))
    if len(a) > 6:
        print(json.dumps(upload_verify(outd, a[6])))


def upload_verify(outd: Path, gs_prefix: str) -> dict:
    """gcloud storage cp each file to gs_prefix, download it back, compare sha256."""
    import hashlib
    import subprocess
    import tempfile
    res = {}
    for name in ("c2_receipts.jsonl", "LEDGER.md"):
        src = outd / name
        dst = gs_prefix.rstrip("/") + "/" + name
        subprocess.run(["gcloud", "storage", "cp", str(src), dst], check=True, capture_output=True)
        with tempfile.TemporaryDirectory() as td:
            back = Path(td) / name
            subprocess.run(["gcloud", "storage", "cp", dst, str(back)], check=True, capture_output=True)
            a, b = hashlib.sha256(src.read_bytes()).hexdigest(), hashlib.sha256(back.read_bytes()).hexdigest()
        res[name] = {"uri": dst, "sha256": a, "readback_sha256": b, "verified": a == b}
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
