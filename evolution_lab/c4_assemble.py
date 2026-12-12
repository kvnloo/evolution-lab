"""Join VM arm rows (OUT/<arm>/results.jsonl + glbs) with local scoring -> ReceiptV2 JSONL (the --threed input of c4_report).

STUDIO_LOCAL_OK=1 uv run --with numpy,scipy,trimesh,pillow,rtree,networkx,lpips,torch python -m evolution_lab.c4_assemble \
    --results DIR --gt GT_DIR --out threed_receipts.jsonl [--no-lpips] [--env k=v ...]
Failed generations become status=failed rows (a failed generation is a measurement). Scoring failures too, with the error in `note`.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from evolution_lab.c4_3d_score import score
from evolution_lab.c4_common import ReceiptV2, check_gates, host_env, write_jsonl

RECIPE = Path(__file__).resolve().parents[1] / "recipes/creative/c4_l4_trellis2_pbr_3d.json"


def gates_from_recipe() -> list[dict]:
    g = json.load(open(RECIPE))["oracle_gates"]
    return [x for x in g if x["metric"] != "usd_total"]  # spend is a run-level gate, checked by the report


def assemble(results: Path, gt: Path, do_lpips: bool, env_extra: dict) -> list[ReceiptV2]:
    gates, out = gates_from_recipe(), []
    for rj in sorted(results.glob("*/results.jsonl")):
        latest = {}  # keep the latest attempt per (arm,item,seed); reruns supersede earlier rows
        for line in open(rj):
            r = json.loads(line)
            latest[(r["arm"], r["item"], r["seed"])] = r
        for r in latest.values():
            env = host_env(env_extra)
            base = dict(wave="c4-3d", arm=r["arm"], item=r["item"], seed=r["seed"], block=r.get("block", 0), slot=r.get("slot", 0))
            if r["status"] != "ok":
                out.append(ReceiptV2(**base, status="failed", latency_s=r.get("latency_s"), env=env, note=r.get("err", "")[:300]))
                continue
            glb = results / r["arm"] / Path(r["glb"]).name
            try:
                with tempfile.TemporaryDirectory() as d:
                    m = score(str(gt / f"{r['item']}.glb"), str(glb), d, do_lpips=do_lpips)
                m = {k: v for k, v in m.items() if isinstance(v, (int, float, bool))}
                m["seconds_per_asset"] = r["latency_s"]
                out.append(ReceiptV2(**base, status="ok", metrics=m, gates=check_gates(m, gates), latency_s=r["latency_s"],
                                     peak_vram_mb=r.get("peak_vram_mb"), env=env | {"load_s": r.get("load_s")}))
            except Exception as e:  # noqa: BLE001
                out.append(ReceiptV2(**base, status="failed", latency_s=r.get("latency_s"), peak_vram_mb=r.get("peak_vram_mb"),
                                     env=env, note=f"scoring failed: {type(e).__name__}: {e}"[:300]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--env", nargs="*", default=[])
    a = ap.parse_args(argv)
    rows = assemble(Path(a.results), Path(a.gt), not a.no_lpips, dict(kv.split("=", 1) for kv in a.env))
    write_jsonl(a.out, rows)
    print("wrote", a.out, len(rows), "rows;", sum(r.status == "ok" for r in rows), "ok")


if __name__ == "__main__":
    main()
