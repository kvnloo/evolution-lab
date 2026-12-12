"""Wave C4 shared shapes: ReceiptV2 rows, ABBA/BAAB ordering, spend guard. Stdlib only."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, field

SCHEMA = "ReceiptV2"


@dataclass
class ReceiptV2:
    """One measurement of one arm on one item. Metrics that were not measured are None, never 0."""
    wave: str                      # "c4-3d" | "c4-cycles"
    arm: str
    item: str
    seed: int
    block: int                     # ABBA/BAAB block index
    slot: int                      # position within the block (0..3)
    status: str                    # "ok" | "failed" | "skipped"
    metrics: dict = field(default_factory=dict)
    gates: dict = field(default_factory=dict)
    latency_s: float | None = None
    peak_vram_mb: float | None = None
    spend_usd: float = 0.0
    env: dict = field(default_factory=dict)
    note: str = ""
    schema: str = SCHEMA
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def host_env(extra: dict | None = None) -> dict:
    return {"host": platform.node(), "machine": platform.machine(), "python": platform.python_version(), **(extra or {})}


def abba_blocks(a: str, b: str, n_blocks: int) -> list[list[str]]:
    """ABBA then BAAB alternating: each arm sees every position equally often over an even n_blocks."""
    return [[a, b, b, a] if i % 2 == 0 else [b, a, a, b] for i in range(n_blocks)]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: str, rows: list[ReceiptV2]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(r.to_json() + "\n")


def check_gates(metrics: dict, gates: list[dict]) -> dict:
    """gates: recipe oracle_gates entries. Returns {name: True|False|None}; None = metric absent."""
    out = {}
    for g in gates:
        v = metrics.get(g["metric"])
        if v is None:
            out[g["name"]] = None
        elif "floor" in g:
            out[g["name"]] = v >= g["floor"]
        else:
            out[g["name"]] = v <= g["ceiling"]
    return out
