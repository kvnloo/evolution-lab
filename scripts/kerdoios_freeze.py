"""VM-side corpus freeze + prereg for the Kerdoios task-level shadow test.

Fetches MBPP-sanitized (all splits) and HumanEval from the HF Hub, builds units (groups, splits, input_sha),
writes units_private.jsonl (hidden tests; stays on the VM), units_public.jsonl, freeze.json and prereg.json.
Run before any model output exists. Usage: kerdoios_freeze.py OUTDIR MODEL_FILE_SHA256 MODEL_LFS_OID CODE_SHA
"""
import hashlib
import json
import os
import sys
import urllib.request

import pyarrow.parquet as pq

from evolution_lab import kerdoios_shadow as K

HF = "https://huggingface.co/api/datasets/{}/tree/main/{}"
RES = "https://huggingface.co/datasets/{}/resolve/main/{}"


def fetch(repo, sub, dst):
    tree = json.load(urllib.request.urlopen(HF.format(repo, sub), timeout=60))
    shas = {}
    for f in tree:
        if f["path"].endswith(".parquet"):
            p = os.path.join(dst, f["path"].replace("/", "__"))
            urllib.request.urlretrieve(RES.format(repo, f["path"]), p)
            raw = open(p, "rb").read()
            assert hashlib.sha256(raw).hexdigest() == f["lfs"]["oid"], f["path"]   # Hub LFS oid readback
            shas[f["path"]] = f["lfs"]["oid"]
    return shas


def main(out, model_sha, model_oid, code_sha):
    os.makedirs(out, exist_ok=True)
    raw_dir = os.path.join(out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    corpus = {}
    corpus.update(fetch("google-research-datasets/mbpp", "sanitized", raw_dir))
    corpus.update(fetch("openai/openai_humaneval", "openai_humaneval", raw_dir))
    raw = []
    for f in sorted(os.listdir(raw_dir)):
        t = pq.read_table(os.path.join(raw_dir, f)).to_pylist()
        if f.startswith("sanitized__prompt"):                      # few-shot prompt split; not task units
            continue
        for r in t:
            if f.startswith("sanitized"):
                raw.append({"uid": f"mbpp/{r['task_id']}", "source": "mbpp", "prompt": r["prompt"],
                            "visible": r["test_list"][0], "hidden": list(r["test_list"]),
                            "test_imports": "\n".join(r["test_imports"])})
            else:
                raw.append({"uid": "humaneval/" + r["task_id"].split("/")[1], "source": "humaneval",
                            "prompt": r["prompt"], "visible": None, "hidden": r["test"],
                            "entry_point": r["entry_point"]})
    raw.sort(key=lambda r: r["uid"])
    units = K.make_units(raw)
    priv = os.path.join(out, "units_private.jsonl")
    pub = os.path.join(out, "units_public.jsonl")
    K._wjl(priv, units)
    K._wjl(pub, [{k: u[k] for k in ("uid", "source", "prompt", "visible", "group", "split", "input_sha")} for u in units])
    # seeded A/A slice: 40 val units, chosen by hash
    val = sorted((u["uid"] for u in units if u["split"] == "val"), key=lambda x: K.sha(f"aa:{K.SEED}:{x}"))[:40]
    open(os.path.join(out, "aa_uids.txt"), "w").write("\n".join(val) + "\n")
    sp = {s: sum(1 for u in units if u["split"] == s) for s in ("train", "val", "test")}
    groups_test = len({u["group"] for u in units if u["split"] == "test"})
    freeze = {"corpus_hf_lfs_oids": corpus, "units_private_sha256": hashlib.sha256(open(priv, "rb").read()).hexdigest(),
              "units_public_sha256": hashlib.sha256(open(pub, "rb").read()).hexdigest(),
              "aa_uids_sha256": hashlib.sha256(open(os.path.join(out, "aa_uids.txt"), "rb").read()).hexdigest(),
              "n_units": len(units), "splits": sp, "n_test_groups": groups_test, "code_sha": code_sha,
              "model_file_sha256": model_sha, "model_hub_lfs_oid": model_oid, "model_hash_match": model_sha == model_oid}
    json.dump(freeze, open(os.path.join(out, "freeze.json"), "w"), indent=1, sort_keys=True)
    prereg = {
        "id": "astra-t2-kerdoios-shadow-v1", "written_before_any_model_output": True, "freeze": freeze,
        "question": "Does an SLM tier on top of ridge/rules cut paired net cost >=10% (95% LB>0) with zero critical drops?",
        "arms": {"F": "frontier-proxy always", "A": "ridge/rules: skip if P(frontier pass)<tau_skip else frontier",
                 "B": "A + SLM-first when P(slm accepted&correct)>=tau_slm; accept iff visible verifier passes else escalate"},
        "units": "MBPP-sanitized (all splits) + HumanEval; group = near-dup cluster (token Jaccard>=%s); split by group hash" % K.DUP_JACCARD,
        "split_cuts_pct": K.SPLIT_CUTS, "seed": K.SEED, "ridge": {"lambda": K.RIDGE_LAMBDA, "feat_dim": K.FEAT_DIM},
        "tau_selection": "val only; min cost s.t. zero drops vs F; test read once",
        "price_card_usd_per_mtok": {"in": K.PRICE_IN, "out": K.PRICE_OUT, "note": "notional; free route is $0 real"},
        "vm_usd_per_hour": K.VM_USD_PER_HOUR, "cost_parts": ["frontier", "slm", "verifier"],
        "critical_drop": "arm hidden-verdict fail while frontier-always passes",
        "primary": {"metric": "1 - sum cost(B)/sum cost(A), cluster bootstrap by group", "min_point_pct": K.MIN_SAVINGS_PCT,
                    "needs": "95% lower bound > 0 and zero critical drops", "bootstrap": K.BOOT},
        "promotion": {"min_independent_offloads": K.MIN_OFFLOADS, "rule": "3/n <= 1% at zero drops"},
        "aa": "40 seeded val units, rep0 vs rep1 for frontier and slm; noise = max flip rate",
        "phase2_gpu": "not unlocked unless gate passes AND SLM needs GPU; SLM here is CPU GGUF",
        "limits": ["public benchmarks may be memorised by the frontier proxy", "frontier proxy = free-route nemotron-3-ultra, "
                   "notional price", "hidden tests overlap the MBPP visible assert", "no repo/session grouping exists in this corpus"],
    }
    json.dump(prereg, open(os.path.join(out, "prereg.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(freeze, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:5])
