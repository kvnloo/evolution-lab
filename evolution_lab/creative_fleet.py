"""Creative-waves Spot L4 fleet: plan / launch / canary / teardown / verify-clean.

Thin variant of voltron_10bench/gcp_fleet.py. Differences, all enforced by `build_create_cmd`:
  * names are always `creative-c-<tag>`; labels `project=creative-waves`
  * L4 zones only in us-east1 -> us-west4 -> us-west1; us-central1 is fenced (asserted at import)
  * Spot, termination=DELETE, pd-balanced, per-VM `--max-run-duration` + in-VM poweroff fuse
  * spend guard refuses any launch whose worst case (fuse * rate) exceeds the cap
  * scratch lives under gs://kraj-gpu-credits-phase0/creative-waves/
Mutating subcommands dry-run unless `--yes`.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

PROJECT = "kraj-gpu-credits"
BUCKET = "gs://kraj-gpu-credits-phase0/creative-waves"
NAME_PREFIX = "creative-c-"
LABELS = "project=creative-waves"
L4_ZONES = ("us-east1-b", "us-east1-c", "us-east1-d", "us-west4-a", "us-west4-c",
            "us-west1-a", "us-west1-b", "us-west1-c")
assert not any(z.startswith("us-central1") for z in L4_ZONES)
MACHINE = "g2-standard-8"
ACCEL = "type=nvidia-l4,count=1"
ONDEMAND_USD_HR = 0.95        # g2-standard-8 + L4 on-demand (C4 measured basis)
SPOT_USD_HR = 0.39            # estimate (g2-standard-8 + L4 spot); billing lands after invoice
DISK_USD_GB_MO = 0.10         # pd-balanced
DEFAULT_CAP_USD = 0.50
CANARY_IMAGE = ("debian-12", "debian-cloud")  # image FAMILY   # canary proves GCS resume + teardown; no GPU driver needed
CANARY_DISK_GB = 20
CANARY_FUSE_MIN = 15
SCOPES = "storage-rw,logging-write,monitoring-write"


@dataclass(frozen=True)
class VMPlan:
    name: str
    zones: tuple[str, ...]
    ckpt_uri: str
    fuse_min: int
    image: tuple[str, str] = CANARY_IMAGE
    disk_gb: int = CANARY_DISK_GB
    on_demand: bool = False


GPU_IMAGE = ("pytorch-2-9-cu129-ubuntu-2204-nvidia-580", "deeplearning-platform-release")  # image FAMILY, driver preinstalled


def make_plan(tag: str, fuse_min: int = CANARY_FUSE_MIN, *, image=CANARY_IMAGE, disk_gb: int = CANARY_DISK_GB, on_demand: bool = False) -> VMPlan:
    assert tag and all(c.isalnum() or c == "-" for c in tag), tag
    return VMPlan(NAME_PREFIX + tag, L4_ZONES, f"{BUCKET}/{tag}/", fuse_min, image, disk_gb, on_demand)


def worst_case_usd(p: VMPlan, n_launches: int = 1) -> float:
    return n_launches * ((ONDEMAND_USD_HR if p.on_demand else SPOT_USD_HR) * p.fuse_min / 60 + DISK_USD_GB_MO * p.disk_gb * p.fuse_min / (30 * 24 * 60))


def spend_guard(p: VMPlan, n_launches: int, cap: float) -> float:
    w = worst_case_usd(p, n_launches)
    if w > cap:
        raise SystemExit(f"spend guard: worst case ${w:.3f} > cap ${cap:.2f}; refusing to launch")
    return w


CANARY_SCRIPT = """#!/bin/bash
(sleep {fuse_s}; poweroff) &
CKPT={ckpt}
now() {{ date -u +%FT%TZ; }}
BOOT=$(cat /proc/sys/kernel/random/boot_id)
if gcloud storage cat "$CKPT"state.json > /tmp/prev.json 2>/dev/null; then
  python3 - "$BOOT" <<'PY' > /tmp/receipt.json
import json, sys
prev = json.load(open("/tmp/prev.json"))
print(json.dumps({{"resumed_from_checkpoint": True, "prior_boot_id": prev["boot_id"], "boot_id": sys.argv[1],
                  "resumed_step": prev["step"] + 1}}))
PY
  gcloud storage cp /tmp/receipt.json "$CKPT"receipt.json
else
  printf '{{"step": 1, "boot_id": "%s", "ts": "%s"}}' "$BOOT" "$(now)" > /tmp/state.json
  gcloud storage cp /tmp/state.json "$CKPT"state.json
fi
sleep 3600
"""


def build_create_cmd(p: VMPlan, zone: str, startup_path: str, *, canary: bool = True) -> list[str]:
    assert zone in L4_ZONES and not zone.startswith("us-central1"), zone
    assert p.name.startswith(NAME_PREFIX)
    image, image_project = p.image
    cmd = ["gcloud", "compute", "instances", "create", p.name, "--project", PROJECT, "--zone", zone,
           "--machine-type", MACHINE, "--accelerator", ACCEL, "--provisioning-model=STANDARD" if p.on_demand else "--provisioning-model=SPOT",
           "--instance-termination-action=DELETE", "--maintenance-policy=TERMINATE",
           "--boot-disk-type=pd-balanced", f"--boot-disk-size={p.disk_gb}GB",
           f"--image-family={image}", f"--image-project={image_project}",
           f"--metadata-from-file=startup-script={startup_path}", f"--scopes={SCOPES}",
           f"--labels={LABELS}", f"--max-run-duration={p.fuse_min * 60}s"]
    assert "pd-ssd" not in " ".join(cmd) and "local-ssd" not in " ".join(cmd)
    return cmd


def _run(cmd, check=False, timeout=300):
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout)


def _gj(args):
    r = _run(["gcloud", *args, "--project", PROJECT, "--format=json"], check=True)
    return json.loads(r.stdout or "[]")


def list_ours() -> list[dict]:
    return _gj(["compute", "instances", "list", f"--filter=name~^{NAME_PREFIX}"])


def list_disks() -> list[dict]:
    return _gj(["compute", "disks", "list", f"--filter=name~^{NAME_PREFIX}"])


def verify_clean() -> dict:
    inst, disks = list_ours(), list_disks()
    return {"instances": [i["name"] for i in inst], "disks": [d["name"] for d in disks],
            "clean": not inst and not disks}


def l4_headroom() -> dict[str, float]:
    """Free spot-L4 GPUs per region in the allowed set (limit - usage)."""
    out = {}
    for region in sorted({z.rsplit("-", 1)[0] for z in L4_ZONES}):
        r = _gj(["compute", "regions", "describe", region])
        q = {x["metric"]: x for x in r["quotas"]}["PREEMPTIBLE_NVIDIA_L4_GPUS"]
        out[region] = q["limit"] - q["usage"]
    return out


def write_startup(p: VMPlan, startup_dir: str) -> str:
    path = f"{startup_dir}/startup_{p.name}.sh"
    with open(path, "w") as f:
        f.write(CANARY_SCRIPT.format(fuse_s=p.fuse_min * 60, ckpt=shlex.quote(p.ckpt_uri)))
    return path


def launch(p: VMPlan, startup_path: str, dry_run: bool = True) -> list[dict]:
    results = []
    for z in p.zones:
        cmd = build_create_cmd(p, z, startup_path)
        if dry_run:
            return results + [{"name": p.name, "zone": z, "cmd": shlex.join(cmd), "dry_run": True}]
        r = _run(cmd)
        ok = r.returncode == 0
        stockout = "RESOURCE_POOL_EXHAUSTED" in r.stderr
        results.append({"name": p.name, "zone": z, "ok": ok,
                        **({} if ok else {"err": r.stderr[-300:], "stockout": stockout})})
        if ok or not stockout:      # only stockouts walk to the next zone; any other error is a bug, stop
            return results
    return results


def launch_with_retry(p: VMPlan, startup_path: str, rounds: int = 6, pause_s: int = 60) -> list[dict]:
    """Walk the zone list; if every zone is stocked out, wait and walk again (Spot L4 stock flaps)."""
    res: list[dict] = []
    for i in range(rounds):
        res += launch(p, startup_path, dry_run=False)
        if res[-1]["ok"] or not res[-1].get("stockout"):
            break
        if i < rounds - 1:
            time.sleep(pause_s)
    return res


GPU_STARTUP = """#!/bin/bash
(sleep {fuse_s}; poweroff) &
sleep infinity
"""


def launch_gpu(tag: str, fuse_min: int, disk_gb: int, cap: float, startup_dir: str, dry_run: bool = True, on_demand: bool = False) -> dict:
    """One Spot L4 DLVM box for long runs. Fuse + spend guard apply; deletion is by `teardown`."""
    p = make_plan(tag, fuse_min, image=GPU_IMAGE, disk_gb=disk_gb, on_demand=on_demand)
    w = spend_guard(p, 1, cap)
    if dry_run:
        return {"dry_run": True, "worst_case_usd": round(w, 3), "cmd": shlex.join(build_create_cmd(p, p.zones[0], "<startup.sh>"))}
    path = f"{startup_dir}/startup_{p.name}.sh"
    with open(path, "w") as f:
        f.write(GPU_STARTUP.format(fuse_s=fuse_min * 60))
    res = launch_with_retry(p, path)
    return {"name": p.name, "worst_case_usd": round(w, 3), "attempts": len(res), "result": res[-1] if res else None}


def delete_ours(dry_run: bool = True) -> list[dict]:
    out = []
    for v in list_ours():
        name, zone = v["name"], v["zone"].rsplit("/", 1)[-1]
        assert name.startswith(NAME_PREFIX)
        cmd = ["gcloud", "compute", "instances", "delete", name, "--project", PROJECT, "--zone", zone,
               "--quiet", "--delete-disks=all"]
        out.append({"name": name, "zone": zone, "ran": not dry_run})
        if not dry_run:
            _run(cmd)
    return out


def _wait_object(uri: str, timeout_s: int) -> bool:
    end = time.time() + timeout_s
    while time.time() < end:
        if _run(["gcloud", "storage", "ls", uri]).returncode == 0:
            return True
        time.sleep(10)
    return False


def run_canary(cap: float, startup_dir: str, tag: str | None = None) -> dict:
    """start VM -> checkpoint in GCS -> delete VM -> relaunch -> resumed receipt -> delete -> verify-clean."""
    tag = tag or f"canary-{uuid.uuid4().hex[:6]}"
    p = make_plan(tag)
    spend_guard(p, 2, cap)
    head = l4_headroom()
    if min(head.values()) < 1:
        raise SystemExit(f"no L4 headroom: {head}")
    path = write_startup(p, startup_dir)
    runs, t0 = [], datetime.now(timezone.utc)
    receipt = {"tag": tag, "ckpt_uri": p.ckpt_uri, "l4_headroom": head, "runs": runs}
    try:
        for phase, wait_uri in (("first", p.ckpt_uri + "state.json"), ("relaunch", p.ckpt_uri + "receipt.json")):
            if phase == "first" and _run(["gcloud", "storage", "ls", p.ckpt_uri + "state.json"]).returncode == 0:
                runs.append({"phase": "first", "skipped": "checkpoint already in GCS (resumed tag)"})
                continue
            start = time.time()
            res = launch_with_retry(p, path)
            if not res or not res[-1]["ok"]:
                raise RuntimeError(f"{phase}: no zone accepted: {res}")
            seen = _wait_object(wait_uri, 600)
            alive_s = time.time() - start
            delete_ours(dry_run=False)
            runs.append({"phase": phase, "zone": res[-1]["zone"], "attempts": len(res), "object_seen": seen,
                         "alive_s": round(alive_s, 1)})
            if not seen:
                raise RuntimeError(f"{phase}: {wait_uri} never appeared")
    finally:
        delete_ours(dry_run=False)
        time.sleep(5)
        receipt["verify_clean"] = verify_clean()
    r = _run(["gcloud", "storage", "cat", p.ckpt_uri + "receipt.json"])
    inner = json.loads(r.stdout) if r.returncode == 0 else {}
    spend = sum(x.get("alive_s", 0) for x in runs) / 3600 * SPOT_USD_HR + \
        DISK_USD_GB_MO * CANARY_DISK_GB * sum(x.get("alive_s", 0) for x in runs) / (30 * 24 * 3600)
    receipt.update({"resumed_from_checkpoint": bool(inner.get("resumed_from_checkpoint")), "resume_detail": inner,
                    "spend_usd_estimated": round(spend, 4), "spend_basis": "wall-clock VM alive time x list rate; invoice lags",
                    "started": t0.isoformat(), "ended": datetime.now(timezone.utc).isoformat()})
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--tag", default="canary-dry")
    c = sub.add_parser("canary")
    c.add_argument("--cap", type=float, default=DEFAULT_CAP_USD)
    c.add_argument("--startup-dir", default="/tmp")
    c.add_argument("--tag", default=None, help="reuse a tag whose checkpoint already exists (skips the first phase)")
    c.add_argument("--yes", action="store_true")
    g = sub.add_parser("gpu")
    g.add_argument("--tag", required=True)
    g.add_argument("--fuse-min", type=int, default=240)
    g.add_argument("--disk-gb", type=int, default=200)
    g.add_argument("--cap", type=float, default=2.0)
    g.add_argument("--startup-dir", default="/tmp")
    g.add_argument("--on-demand", action="store_true", help="STANDARD provisioning (~$0.95/h) after a Spot preemption")
    g.add_argument("--yes", action="store_true")
    sub.add_parser("status")
    t = sub.add_parser("teardown")
    t.add_argument("--yes", action="store_true")
    sub.add_parser("verify-clean")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        p = make_plan(a.tag)
        print(json.dumps({"plan": p.__dict__ | {"zones": list(p.zones)}, "worst_case_usd_2_launches": round(worst_case_usd(p, 2), 4),
                          "l4_headroom": l4_headroom(),
                          "first_create_cmd": shlex.join(build_create_cmd(p, p.zones[0], "<startup.sh>"))}, indent=2))
    elif a.cmd == "canary":
        if not a.yes:
            p = make_plan("canary-dry")
            print(f"DRY-RUN worst case ${spend_guard(p, 2, a.cap):.3f} (cap ${a.cap:.2f}); pass --yes to launch")
            return
        rec = run_canary(a.cap, a.startup_dir, a.tag)
        print(json.dumps(rec, indent=2))
        sys.exit(0 if rec["resumed_from_checkpoint"] and rec["verify_clean"]["clean"] else 1)
    elif a.cmd == "gpu":
        print(json.dumps(launch_gpu(a.tag, a.fuse_min, a.disk_gb, a.cap, a.startup_dir, dry_run=not a.yes, on_demand=a.on_demand), indent=2))
    elif a.cmd == "status":
        for v in list_ours():
            print(v["name"], v["zone"].rsplit("/", 1)[-1], v["status"])
    elif a.cmd == "teardown":
        print(json.dumps(delete_ours(dry_run=not a.yes), indent=2))
    elif a.cmd == "verify-clean":
        r = verify_clean()
        print(json.dumps(r))
        sys.exit(0 if r["clean"] else 1)


if __name__ == "__main__":
    main()
