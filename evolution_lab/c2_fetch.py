"""C2 VM step 1: download pinned weights and verify every file's sha256 against the frozen manifest. Fail closed.

python c2_fetch.py MANIFEST.json LOCAL_ROOT   -> LOCAL_ROOT/<key>/..., LOCAL_ROOT/weights_verified.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_blob_oid(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main(manifest_path: str, root: str) -> None:
    from huggingface_hub import snapshot_download
    m = json.load(open(manifest_path))
    root_p = Path(root)
    report = {"manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(), "repos": {}, "ok": True}
    for key, spec in m.items():
        t0 = time.time()
        d = root_p / key
        snapshot_download(spec["repo"], revision=spec["revision"], local_dir=d, allow_patterns=list(spec["files"]))
        bad, checked = [], 0
        for rel, meta in spec["files"].items():
            p = d / rel
            if not p.is_file() or p.stat().st_size != meta["size"]:
                bad.append({"file": rel, "why": "missing_or_size"})
                continue
            if meta["sha256"]:
                got, want = sha256_file(p), meta["sha256"]
            else:
                got, want = git_blob_oid(p), meta["git_oid"]
            checked += 1
            if got != want:
                bad.append({"file": rel, "why": "hash_mismatch", "got": got, "want": want})
        report["repos"][key] = {"repo": spec["repo"], "revision": spec["revision"], "files_checked": checked, "bad": bad,
                                "seconds": round(time.time() - t0, 1)}
        report["ok"] &= not bad
    (root_p / "weights_verified.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["ok"] else 2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
