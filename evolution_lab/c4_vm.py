"""Wave C4 dev/run VM on Spot L4 (DLVM image, 250 GB pd-balanced). Thin layer over creative_fleet.

up   --hours H   launch (spend-guarded; cap $8 minus --already-spent), prints zone
down             delete every creative-c-* VM + disks, then verify-clean
Uses fuse = H hours (--max-run-duration + in-VM poweroff), so a forgotten VM cannot outlive the plan.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile

from evolution_lab import creative_fleet as cf

IMAGE = ("pytorch-2-9-cu129-ubuntu-2204-nvidia-580", "deeplearning-platform-release")
DISK_GB = 250
CAP = 8.0
STARTUP = "#!/bin/bash\n(sleep {fuse_s}; poweroff) &\nsleep infinity\n"


def cost(p: cf.VMPlan) -> float:
    h = p.fuse_min / 60
    return cf.SPOT_USD_HR * h + cf.DISK_USD_GB_MO * DISK_GB * h / 720


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up")
    u.add_argument("--hours", type=float, default=3.0)
    u.add_argument("--tag", default="c4-dev")
    u.add_argument("--already-spent", type=float, default=0.0)
    d = sub.add_parser("down")
    d.add_argument("--tag", default="c4-dev")
    a = ap.parse_args(argv)
    if a.cmd == "up":
        p = cf.make_plan(a.tag, fuse_min=int(a.hours * 60))
        w = cost(p)
        if a.already_spent + w > CAP:
            sys.exit(f"spend guard: {a.already_spent:.2f}+{w:.2f} > {CAP}")
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
            f.write(STARTUP.format(fuse_s=p.fuse_min * 60))
        res = cf.launch_with_retry(p, f.name, rounds=12, pause_s=60, image=IMAGE, disk_gb=DISK_GB)
        ok = bool(res) and res[-1]["ok"]
        print(json.dumps({"name": p.name, "ok": ok, "zone": res[-1].get("zone"), "attempts": len(res),
                          "worst_case_usd": round(w, 3)}))
        sys.exit(0 if ok else 1)
    # Other waves (C2) share the creative-c- prefix: delete only this tag's VM, never cf.delete_ours().
    name = cf.NAME_PREFIX + a.tag
    for v in cf.list_ours():
        if v["name"] == name:
            cf._run(["gcloud", "compute", "instances", "delete", name, "--project", cf.PROJECT,
                     "--zone", v["zone"].rsplit("/", 1)[-1], "--quiet", "--delete-disks=all"])
    left = [v["name"] for v in cf.list_ours() if v["name"] == name] + [d["name"] for d in cf.list_disks() if d["name"] == name]
    print(json.dumps({"deleted": name, "leftover": left}))
    sys.exit(0 if not left else 1)


if __name__ == "__main__":
    main()
