"""Aggregate ReceiptV2 JSONL -> LEDGER.md tables; upload to GCS and verify readback by sha256.

python -m evolution_lab.c4_report --cycles cycles_receipts.jsonl --threed threed_receipts.jsonl --out LEDGER.md \
    [--spend-usd X --spend-note ...] [--upload gs://.../c4/]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def rows(path):
    return [json.loads(l) for l in open(path)] if path and Path(path).exists() else []


def fmt(xs, nd=3):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{st.mean(xs):.{nd}f} ± {st.pstdev(xs):.{nd}f} (n={len(xs)})" if len(xs) > 1 else f"{xs[0]:.{nd}f} (n=1)"


def table(rs, cols, key="arm", expected=None):
    by = defaultdict(list)
    for r in rs:
        by[r[key]].append(r)
    head = "| arm | ok/total | " + " | ".join(c for c, _ in cols) + " | gates passed (rate) |\n|---|---|" + "---|" * len(cols) + "---|\n"
    out = head
    for arm, g in sorted(by.items()):
        ok = [r for r in g if r["status"] == "ok"]
        cells = []
        for _, f in cols:
            cells.append(fmt([f(r) for r in ok]))
        gp = defaultdict(list)
        for r in ok:
            for k, v in r["gates"].items():
                if v is not None:
                    gp[k].append(v)
        gates = ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(gp.items())) or "n/a"
        out += f"| {arm} | {len(ok)}/{expected or len(g)} | " + " | ".join(cells) + f" | {gates} |\n"
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def upload_verify(paths, dest):
    res = {}
    for p in paths:
        uri = dest.rstrip("/") + "/" + Path(p).name
        subprocess.run(["gcloud", "storage", "cp", p, uri], check=True, capture_output=True)
        back = subprocess.run(["gcloud", "storage", "cat", uri], check=True, capture_output=True).stdout
        res[uri] = {"sha256_local": sha(p), "sha256_readback": hashlib.sha256(back).hexdigest(), "bytes": len(back)}
        res[uri]["verified"] = res[uri]["sha256_local"] == res[uri]["sha256_readback"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles")
    ap.add_argument("--threed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spend-usd", type=float, default=0.0)
    ap.add_argument("--spend-note", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--upload")
    ap.add_argument("--allow-incomplete", action="store_true", help="emit LEDGER with a GAPS section instead of refusing")
    a = ap.parse_args(argv)
    cy, td = rows(a.cycles), rows(a.threed)
    # done-gate: 3 arms with >=1 ok row each, cycles present, spend known and under cap
    problems = []
    for arm in ("trellis2", "step1x3d", "partcrafter"):
        if not any(r["arm"] == arm and r["status"] == "ok" for r in td):
            problems.append(f"3D arm {arm}: no ok rows")
    if not any(r["status"] == "ok" for r in cy):
        problems.append("cycles: no ok rows")
    if a.spend_usd <= 0 or a.spend_usd > 8:
        problems.append(f"spend {a.spend_usd} outside (0, 8]")
    if problems and not a.allow_incomplete:
        sys.exit("c4_report refusing: " + "; ".join(problems) + " (use --allow-incomplete to report honestly with gaps)")
    md = "# Wave C4 LEDGER\n\n"
    md += f"Spend: ${a.spend_usd:.2f} (cap $8). {a.spend_note}\n\n"
    if td:
        md += "## 3D: TRELLIS.2 vs Step1X-3D vs PartCrafter (BiRefNet cutouts, Khronos CC0 GT)\n\n"
        g = lambda k: (lambda r: r["metrics"].get(k))  # noqa: E731
        md += table(td, [("chamfer ↓", g("chamfer_distance")), ("F-score@0.05 ↑", g("f_score")),
                         ("watertight ratio ↑", g("watertight_ratio")), ("LPIPS ↓", g("lpips")),
                         ("PBR coverage ↑", g("pbr_channel_coverage")), ("latency s ↓", lambda r: r.get("latency_s")),
                         ("peak VRAM MB", lambda r: r.get("peak_vram_mb"))], expected=6) + "\n"
    if cy:
        md += "## Quackles Cycles: fewer samples + OIDN denoiser (crop SSIM vs 1024spp reference, 3 dense crops, min over crops)\n\n"
        g = lambda k: (lambda r: r["metrics"].get(k))  # noqa: E731
        md += table(cy, [("crop sim ↑", g("crop_similarity")), ("sec/frame ↓", g("seconds_per_frame"))]) + "\n"
    if problems:
        md += "## GAPS (incomplete run)\n\n" + "".join(f"- {p}\n" for p in problems) + "\n"
    md += a.notes + "\n"
    Path(a.out).write_text(md)
    print(md)
    if a.upload:
        paths = [p for p in (a.cycles, a.threed, a.out) if p]
        res = upload_verify(paths, a.upload)
        print(json.dumps(res, indent=1))
        sys.exit(0 if all(v["verified"] for v in res.values()) else 1)


if __name__ == "__main__":
    main()
