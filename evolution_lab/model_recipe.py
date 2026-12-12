"""Model-as-Code: deterministic, fail-closed recipes for creative-model speedups.

A recipe is a JSON file pinning the base model SHA, dataset SHA-256, hardware,
budget, seeds, privacy tier and oracle gates. ``validate_recipe`` rejects anything
that could leak private data to a public repo, burn money, or ship a speedup
without a quality gate. ``render_recreate_script`` turns a valid recipe into a
reproducible ``recreate.sh`` that emits a receipt shaped like ``receipt.py``.

Stdlib only. Never downloads weights itself; the rendered script is run by a human
or worker on the declared hardware.

    python3 -m evolution_lab.model_recipe validate recipes/creative
    python3 -m evolution_lab.model_recipe recreate recipes/creative/c1_mflux_z_image_turbo.json
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .receipt import MUTATION_NA, json_quote

MODALITIES = ("image", "video", "3d", "world", "llm")
HARDWARE = ("m5-max-36gb", "vertex-spot-l4-24gb", "local-cpu")
PRIVACY_TIERS = ("public-generalist", "private-cold")
GATE_KINDS = ("quality", "latency", "cost")
PERMISSIVE_LICENSES = ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC")
PRIVATE_NAMESPACES = (
    "maya",
    "quackles-artifacts",
    "launch-videos",
    "forme-showroom",
    "taste-data",
    "formcoach-private",
    "hermes-traces",
    "z0live-tv",
    "sci-fi",
    "cairn-engine",
    "oss-factory",
)
NONCOMMERCIAL_MARKERS = ("flux.1-dev", "flux1-dev", "flux.2-dev", "flux2-dev", "hunyuan")
COLD_SCHEMES = ("r2://", "s3://", "b2://")
EXPIRING_BUCKET = "kraj-gpu-credits"
FORBIDDEN_REGION = "us-central1"
MIN_FREE_GIB_FLOOR = 20

_PRIVATE_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(n) for n in PRIVATE_NAMESPACES) + r")(?![a-z0-9])",
    re.IGNORECASE,
)
_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass
class ModelRecipe:
    recipe_id: str
    modality: str
    base_model_repo: str
    base_model_sha: str
    base_license_spdx: str
    speedup_lever: str
    hardware_target: str
    region: str
    budget_cap_usd: float
    seed_set: List[int]
    dataset_uri: str
    dataset_sha256: str
    privacy_tier: str
    public_hf_repo: Optional[str]
    active_scratch_uri: str
    cold_archive_uri: str
    oracle_gates: List[Dict[str, Any]]
    receipt_kind: str
    command: str
    min_studio_free_gib: int = MIN_FREE_GIB_FLOOR

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelRecipe":
        if not isinstance(data, dict):
            raise ValueError("recipe must be a JSON object")
        names = [f.name for f in fields(cls)]
        unknown = sorted(set(data) - set(names))
        if unknown:
            raise ValueError("unknown recipe field(s): " + ", ".join(unknown))
        required = [f.name for f in fields(cls) if f.name != "min_studio_free_gib"]
        missing = [n for n in required if n not in data]
        if missing:
            raise ValueError("missing recipe field(s): " + ", ".join(missing))
        return cls(**{n: data[n] for n in names if n in data})

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _strings(recipe: ModelRecipe, names: List[str]) -> List[str]:
    return [getattr(recipe, n) for n in names if isinstance(getattr(recipe, n), str)]


def validate_recipe(recipe: ModelRecipe) -> List[str]:
    """Return a list of rejection reasons. Empty means the recipe is allowed."""
    e: List[str] = []

    for name in ("recipe_id", "base_model_repo", "base_license_spdx", "speedup_lever",
                 "region", "dataset_uri", "receipt_kind", "command"):
        value = getattr(recipe, name)
        if not isinstance(value, str) or not value.strip():
            e.append(f"{name} must be a non-empty string")
    if isinstance(recipe.recipe_id, str) and recipe.recipe_id.strip() \
            and not _ID_RE.match(recipe.recipe_id):
        e.append("recipe_id may only contain letters, digits, '_', '.', '-'")

    if recipe.modality not in MODALITIES:
        e.append(f"modality must be one of {list(MODALITIES)}")
    if recipe.hardware_target not in HARDWARE:
        e.append(f"hardware_target must be one of {list(HARDWARE)}")
    if recipe.privacy_tier not in PRIVACY_TIERS:
        e.append(f"privacy_tier must be one of {list(PRIVACY_TIERS)}")

    if not (isinstance(recipe.base_model_sha, str) and _SHA1_RE.match(recipe.base_model_sha)):
        e.append("base_model_sha must be a pinned 40-hex commit SHA")
    if not (isinstance(recipe.dataset_sha256, str) and _SHA256_RE.match(recipe.dataset_sha256)):
        e.append("dataset_sha256 must be a 64-hex SHA-256")

    # --- public release fence -------------------------------------------------
    if recipe.public_hf_repo is not None:
        if not isinstance(recipe.public_hf_repo, str) or not recipe.public_hf_repo.strip():
            e.append("public_hf_repo must be null or a non-empty string")
        else:
            if recipe.privacy_tier != "public-generalist":
                e.append("public_hf_repo requires privacy_tier == public-generalist")
            if recipe.base_license_spdx not in PERMISSIVE_LICENSES:
                e.append(
                    "public_hf_repo requires a permissive base license "
                    f"{list(PERMISSIVE_LICENSES)}, got {recipe.base_license_spdx!r}"
                )
            scanned = _strings(recipe, ["base_model_repo", "dataset_uri", "public_hf_repo",
                                        "speedup_lever", "active_scratch_uri",
                                        "cold_archive_uri", "command"])
            for text in scanned:
                hit = _PRIVATE_RE.search(text)
                if hit:
                    e.append(
                        f"public_hf_repo blocked: private namespace {hit.group(0)!r} "
                        f"appears in {text!r}"
                    )

    # --- non-commercial fence (always) ---------------------------------------
    for text in _strings(recipe, ["base_model_repo", "speedup_lever", "dataset_uri",
                                  "public_hf_repo"]):
        norm = text.lower().replace("_", "-")
        for marker in NONCOMMERCIAL_MARKERS:
            if marker in norm:
                e.append(f"non-commercial model/weights marker {marker!r} in {text!r}")

    # --- region / hardware / budget ------------------------------------------
    if isinstance(recipe.region, str) and recipe.region.strip().lower() == FORBIDDEN_REGION:
        e.append(f"region {FORBIDDEN_REGION} is forbidden")
    if not _is_num(recipe.budget_cap_usd):
        e.append("budget_cap_usd must be a number")
    elif recipe.budget_cap_usd < 0:
        e.append("budget_cap_usd must not be negative")
    if recipe.hardware_target == "vertex-spot-l4-24gb":
        if not _is_num(recipe.budget_cap_usd) or recipe.budget_cap_usd <= 0:
            e.append("vertex-spot-l4-24gb requires budget_cap_usd > 0")
        if isinstance(recipe.speedup_lever, str) and "fp4" in recipe.speedup_lever.lower():
            e.append("fp4 is unsupported on L4 (Ada); use INT4/FP8 instead")

    # --- storage -------------------------------------------------------------
    cold = recipe.cold_archive_uri
    if not isinstance(cold, str) or not cold.strip():
        e.append("cold_archive_uri must be a non-empty non-expiring URI")
    else:
        if EXPIRING_BUCKET in cold:
            e.append(f"{EXPIRING_BUCKET} expires; it may only be active_scratch_uri, "
                     "never cold_archive_uri")
        elif not cold.startswith(COLD_SCHEMES):
            e.append(f"cold_archive_uri must start with one of {list(COLD_SCHEMES)}")
    if not isinstance(recipe.active_scratch_uri, str) or not recipe.active_scratch_uri.strip():
        e.append("active_scratch_uri must be a non-empty string")

    # --- determinism ---------------------------------------------------------
    if not isinstance(recipe.seed_set, list) or not recipe.seed_set \
            or not all(_is_int(s) for s in recipe.seed_set):
        e.append("seed_set must be a non-empty list of integers")

    # --- oracle gates: never speed-only --------------------------------------
    gates = recipe.oracle_gates
    if not isinstance(gates, list) or not all(isinstance(g, dict) for g in gates):
        e.append("oracle_gates must be a list of objects")
        gates = []
    kinds = set()
    for i, g in enumerate(gates):
        kind = g.get("kind")
        if kind not in GATE_KINDS:
            e.append(f"oracle_gates[{i}].kind must be one of {list(GATE_KINDS)}")
            continue
        if not isinstance(g.get("name"), str) or not g.get("name") \
                or not isinstance(g.get("metric"), str) or not g.get("metric"):
            e.append(f"oracle_gates[{i}] needs non-empty name and metric")
        if not (_is_num(g.get("floor")) or _is_num(g.get("ceiling"))):
            e.append(f"oracle_gates[{i}] needs a numeric floor or ceiling")
        kinds.add(kind)
    if "quality" not in kinds:
        e.append("oracle_gates needs at least one quality gate (never speed-only)")
    if not kinds & {"latency", "cost"}:
        e.append("oracle_gates needs a latency or cost gate alongside quality")

    if not _is_int(recipe.min_studio_free_gib) or recipe.min_studio_free_gib < MIN_FREE_GIB_FLOOR:
        e.append(f"min_studio_free_gib must be an integer >= {MIN_FREE_GIB_FLOOR}")

    return e


def load_recipe(path: Any) -> ModelRecipe:
    return ModelRecipe.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_dir(directory: Any) -> Dict[str, List[str]]:
    """Validate every top-level ``*.json`` in directory. Returns {filename: errors}, failures only."""
    out: Dict[str, List[str]] = {}
    for path in sorted(Path(directory).glob("*.json")):
        try:
            errors = validate_recipe(load_recipe(path))
        except (ValueError, OSError) as exc:
            errors = [f"unreadable recipe: {exc}"]
        if errors:
            out[path.name] = errors
    return out


# --- recreate.sh ---------------------------------------------------------------

def _q(value: Any) -> str:
    return shlex.quote(str(value))


def _rclone_dest(uri: str) -> str:
    scheme, _, rest = uri.partition("://")
    return f"{scheme}:{rest}"


def _scratch_default(recipe: ModelRecipe) -> str:
    uri = recipe.active_scratch_uri
    if uri.startswith("file://"):
        return uri[len("file://"):]
    return f"${{TMPDIR:-/tmp}}/{recipe.recipe_id}"


def _receipt_line(text: str) -> str:
    return "printf '%s\\n' " + _q(text)


def render_recreate_script(recipe: ModelRecipe) -> str:
    """Deterministic bash for recreating the recipe. Raises ValueError if invalid."""
    problems = validate_recipe(recipe)
    if problems:
        raise ValueError("invalid recipe: " + "; ".join(problems))

    scratch = _scratch_default(recipe)
    scratch_assign = (
        f'SCRATCH_DIR="${{SCRATCH_DIR:-{scratch}}}"'
        if "$" in scratch
        else f"SCRATCH_DIR=\"${{SCRATCH_DIR:-}}\"\n[ -n \"$SCRATCH_DIR\" ] || SCRATCH_DIR={_q(scratch)}"
    )
    if recipe.dataset_uri.startswith("file://"):
        dataset_assign = (
            'REPO_ROOT="${RECIPE_REPO_ROOT:-$(git rev-parse --show-toplevel)}"\n'
            f"DATASET_PATH={_q(recipe.dataset_uri[len('file://'):])}\n"
            'case "$DATASET_PATH" in /*) ;; *) DATASET_PATH="$REPO_ROOT/$DATASET_PATH" ;; esac'
        )
    else:
        dataset_assign = (
            'REPO_ROOT="${RECIPE_REPO_ROOT:-$(git rev-parse --show-toplevel)}"\n'
            ': "${DATASET_PATH:?set DATASET_PATH to a local copy of the pinned dataset}"'
        )

    gate_summary = "; ".join(
        f"{g['kind']}:{g['name']}:{g['metric']}" for g in recipe.oracle_gates
    )
    seeds = ",".join(str(s) for s in recipe.seed_set)

    lines = [
        "#!/usr/bin/env bash",
        f"# Generated by evolution_lab.model_recipe from recipe {recipe.recipe_id}. Do not edit;",
        "# change the recipe JSON and re-render.",
        "set -euo pipefail",
        "",
        f"RECIPE_ID={_q(recipe.recipe_id)}",
        f"MODALITY={_q(recipe.modality)}",
        f"HARDWARE_TARGET={_q(recipe.hardware_target)}",
        f"REGION={_q(recipe.region)}",
        f"BUDGET_CAP_USD={_q(recipe.budget_cap_usd)}",
        f"BASE_MODEL_REPO={_q(recipe.base_model_repo)}",
        f"BASE_MODEL_SHA={_q(recipe.base_model_sha)}",
        f"DATASET_SHA256={_q(recipe.dataset_sha256)}",
        f"SEED_SET={_q(seeds)}",
        f"COLD_ARCHIVE_URI={_q(recipe.cold_archive_uri)}",
        f"COLD_ARCHIVE_DEST={_q(_rclone_dest(recipe.cold_archive_uri))}",
        f"MIN_STUDIO_FREE_GIB={int(recipe.min_studio_free_gib)}",
        f"COMMAND={_q(recipe.command)}",
        scratch_assign,
        dataset_assign,
        "export RECIPE_ID MODALITY HARDWARE_TARGET REGION BUDGET_CAP_USD",
        "export BASE_MODEL_REPO BASE_MODEL_SHA SEED_SET SCRATCH_DIR DATASET_PATH",
        "",
        "sha256_of() {",
        '  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d" " -f1;',
        '  else shasum -a 256 "$1" | cut -d" " -f1; fi',
        "}",
        "",
        "# 1. Studio free-disk gate (refuse to start a run that could fill the disk).",
        'STUDIO_PATH="${STUDIO_PATH:-$HOME}"',
        'FREE_KIB="$(df -Pk "$STUDIO_PATH" | awk \'NR==2 {print $4}\')"',
        'if [ "$FREE_KIB" -lt $((MIN_STUDIO_FREE_GIB * 1024 * 1024)) ]; then',
        '  echo "refusing: $STUDIO_PATH has $((FREE_KIB / 1024 / 1024)) GiB free,'
        ' need $MIN_STUDIO_FREE_GIB" >&2',
        "  exit 3",
        "fi",
        "",
        "# 2. Pin the dataset by SHA-256 (the base model is pinned by BASE_MODEL_SHA).",
        '[ -f "$DATASET_PATH" ] || { echo "dataset not found: $DATASET_PATH" >&2; exit 4; }',
        'ACTUAL_SHA="$(sha256_of "$DATASET_PATH")"',
        'if [ "$ACTUAL_SHA" != "$DATASET_SHA256" ]; then',
        '  echo "dataset sha256 mismatch: $ACTUAL_SHA != $DATASET_SHA256" >&2',
        "  exit 5",
        "fi",
        "",
        "# 3. Run the recipe command against the pinned inputs.",
        'mkdir -p "$SCRATCH_DIR/checkpoints"',
        'cd "$REPO_ROOT"',
        'bash -c "$COMMAND"',
        "",
        "# 4. Emit a receipt compatible with evolution_lab/receipt.py.",
        'HEAD_REV="$(git rev-parse HEAD 2>/dev/null || echo unknown)"',
        "{",
        '  printf \'issue: %s\\n\' "$RECIPE_ID"',
        '  printf \'base_revision: %s\\n\' "$HEAD_REV"',
        '  printf \'head_revision: %s\\n\' "$HEAD_REV"',
        "  printf 'tests:\\n'",
        "  " + _receipt_line("  red: " + json_quote("n/a (recreate run; red evidence lives in the recipe PR)")),
        "  " + _receipt_line("  green: " + json_quote(recipe.command)),
        "  " + _receipt_line("  sabotage: " + json_quote("n/a (not exercised by recreate)")),
        f"  printf 'mutation: {MUTATION_NA}\\n'",
        "  printf 'runtime_evidence:\\n'",
        "  " + _receipt_line("- " + json_quote(
            f"recreate.sh recipe={recipe.recipe_id} receipt_kind={recipe.receipt_kind} "
            f"gates=[{gate_summary}]")),
        "  printf 'limitations:\\n'",
        "  printf '%s\\n' '- joules_unknown' '- pareto_point_unasserted'",
        "  printf 'ai_assistance: unattended\\n'",
        '} > "$SCRATCH_DIR/receipt.yaml"',
        "",
        "# 5. Upload checkpoints to cold archive, verify readback, only then delete scratch.",
        'if [ -d "$SCRATCH_DIR/checkpoints" ]; then',
        '  rclone copy "$SCRATCH_DIR/checkpoints" "$COLD_ARCHIVE_DEST"',
        '  rclone copyto "$SCRATCH_DIR/receipt.yaml" "$COLD_ARCHIVE_DEST/receipt.yaml"',
        "  # readback: re-hash remote against local; any difference aborts before deletion",
        '  rclone check "$SCRATCH_DIR/checkpoints" "$COLD_ARCHIVE_DEST" --one-way',
        '  case "$SCRATCH_DIR" in ""|"/") echo "unsafe SCRATCH_DIR" >&2; exit 6 ;; esac',
        '  rm -rf -- "$SCRATCH_DIR/checkpoints"',
        "fi",
        'echo "recipe $RECIPE_ID done; receipt: $SCRATCH_DIR/receipt.yaml"',
        "",
    ]
    return "\n".join(lines)


# --- CLI -------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m evolution_lab.model_recipe")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_val = sub.add_parser("validate", help="validate every *.json recipe in a directory")
    p_val.add_argument("directory")
    p_rec = sub.add_parser("recreate", help="print recreate.sh for one recipe file")
    p_rec.add_argument("file")
    args = parser.parse_args(argv)

    if args.cmd == "validate":
        directory = Path(args.directory)
        if not directory.is_dir():
            print(f"not a directory: {directory}", file=sys.stderr)
            return 2
        count = len(list(directory.glob("*.json")))
        if count == 0:
            print(f"no recipes found in {directory}", file=sys.stderr)
            return 1
        failures = validate_dir(directory)
        for name, errors in failures.items():
            for err in errors:
                print(f"FAIL {name}: {err}", file=sys.stderr)
        if failures:
            print(f"{len(failures)}/{count} recipe(s) rejected", file=sys.stderr)
            return 1
        print(f"OK {count} recipe(s) valid")
        return 0

    try:
        script = render_recreate_script(load_recipe(args.file))
    except (ValueError, OSError) as exc:
        print(f"FAIL {args.file}: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(script)
    return 0


if __name__ == "__main__":
    sys.exit(main())
