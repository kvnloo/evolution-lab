"""Frontier-proxy generation for the Kerdoios shadow test (runs on the host; HTTP only, no weights).

Reads units_public.jsonl (stdin or file), calls the pinned OpenAI-compatible route with the SAME task prompt the SLM
sees, and writes one row per (uid, rep): text, tokens_in/out (API usage; chars/4 flagged when absent), wall.
Usage: kerdoios_frontier.py UNITS.jsonl OUT.jsonl [--rep N] [--uids FILE] [--limit N]
"""
import argparse
import concurrent.futures as cf
import json
import time
import urllib.request

from evolution_lab import kerdoios_shadow as K

URL = "http://127.0.0.1:8749/v1/chat/completions"
MODEL = "vllm-sr/m/nemotron-3-ultra"


def call(u, rep, max_tokens, retries=7):
    body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": K.task_prompt(u)}]}).encode()
    last = ""
    for i in range(retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(URL, body, {"Content-Type": "application/json", "X-Privacy-Tier": "T0"})  # public benchmark text
            d = json.loads(urllib.request.urlopen(req, timeout=240).read())
            ch = d["choices"][0]
            us = d.get("usage") or {}
            text = ch["message"].get("content") or ""
            est = not us.get("prompt_tokens")
            return {"uid": u["uid"], "rep": rep, "text": text, "wall": time.time() - t0, "finish": ch.get("finish_reason"),
                    "tokens_in": us.get("prompt_tokens") or len(K.task_prompt(u)) // 4,
                    "tokens_out": us.get("completion_tokens") or len(text) // 4, "tokens_estimated": est,
                    "model_returned": d.get("model")}
        except Exception as e:                                 # rate limit / gateway; back off and retry
            last = repr(e)
            time.sleep(min(90, 10 * 2 ** i))
    return {"uid": u["uid"], "rep": rep, "text": "", "wall": 0.0, "finish": "infra_fail", "error": last,
            "tokens_in": 0, "tokens_out": 0, "tokens_estimated": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units")
    ap.add_argument("out")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--uids", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1500)
    a = ap.parse_args()
    units = K._jl(a.units)
    if a.uids:
        keep = set(open(a.uids).read().split())
        units = [u for u in units if u["uid"] in keep]
    if a.limit:
        units = units[: a.limit]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda u: call(u, a.rep, a.max_tokens), units))
    K._wjl(a.out, rows)
    bad = [r for r in rows if r["finish"] in ("infra_fail", "length") or not r["text"]]
    print(json.dumps({"n": len(rows), "infra_or_truncated_or_empty": len(bad),
                      "finish": sorted({str(r['finish']) for r in rows}),
                      "tok_out_med": sorted(r["tokens_out"] for r in rows)[len(rows) // 2] if rows else None}))


if __name__ == "__main__":
    main()
