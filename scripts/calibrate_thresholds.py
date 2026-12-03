"""Calibrate the Jev (high, low) thresholds on the synthetic calibration set and freeze them.

Reads the cases, the Jev records and the second-judge records. Writes calibration.json
under runs/p14-*, and (when a pair qualifies) the frozen protocol under configs/phase1/.
The protocol holds numbers, hashes, model names and counts only: no held-out text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from analyze_phase1 import write_json
from semantic_protocol import (
    JUDGES, SECOND_MODEL, TASKS, decide_jev, protocol_hash, request_hash,
)

ROOT = Path(__file__).resolve().parents[1]
GRID_HIGH = (0.6, 0.7, 0.8, 0.9)
GRID_LOW = (0.1, 0.2, 0.3, 0.4)
MAX_FALSE_PASS = 0.02
DEFAULT_SEED = 20261202

DEFAULT_CASES = "runs/p14-calibration-set-v1/cases.jsonl"
DEFAULT_JEV = "runs/p14-jev-calibration-v1/records.jsonl"
DEFAULT_SECOND = "runs/p14-second-calibration-v1/records.jsonl"
DEFAULT_OUT = "runs/p14-calibration-v1"
DEFAULT_PROTOCOL = "configs/phase1/semantic-protocol.json"


def _rate(n_hit: int, n: int) -> float | None:
    return n_hit / n if n else None


def _errored(record: dict | None) -> bool:
    return (record is None or bool(record.get("error")) or bool(record.get("skip_reason"))
            or record.get("p_task_valid") is None or record.get("p_material_error") is None)


def _index(records: list[dict]) -> dict[str, dict]:
    return {r["item_id"]: r for r in records}  # later record wins


def threshold_table(cases: list[dict], jev_records: list[dict]) -> list[dict]:
    """One row per (task, high, low). Errored, skipped and missing records are excluded
    from every rate and counted in n_errored / n_missing."""
    by_id = _index(jev_records)
    tasks = list(TASKS) + sorted({c["task"] for c in cases} - set(TASKS))
    table = []
    for task in tasks:
        task_cases = [c for c in cases if c["task"] == task]
        n_missing = sum(1 for c in task_cases if c["item_id"] not in by_id)
        live = [(c, by_id[c["item_id"]]) for c in task_cases
                if c["item_id"] in by_id and not _errored(by_id[c["item_id"]])]
        n_errored = len(task_cases) - n_missing - len(live)
        for high in GRID_HIGH:
            for low in GRID_LOW:
                n_unc = 0
                faults: dict[str, list[int]] = {}
                right_n = right_ok = 0
                for c, r in live:
                    decision = decide_jev(r["p_task_valid"], r["p_material_error"], high, low)
                    n_unc += decision == "uncertain"
                    if c["kind"] == "known_wrong":
                        cell = faults.setdefault(c["fault_type"], [0, 0])
                        cell[0] += 1
                        cell[1] += decision == "pass"
                    elif c["kind"] == "known_right" and r.get("p_equivalent") is not None:
                        right_n += 1
                        right_ok += r["p_equivalent"] >= high
                n_wrong = sum(v[0] for v in faults.values())
                n_fp = sum(v[1] for v in faults.values())
                table.append({
                    "task": task, "high": high, "low": low,
                    "n_known_wrong": n_wrong, "n_false_pass": n_fp,
                    "false_pass_rate": _rate(n_fp, n_wrong),
                    "by_fault_type": {f: {"n": v[0], "false_pass": v[1],
                                          "false_pass_rate": _rate(v[1], v[0])}
                                      for f, v in sorted(faults.items())},
                    "n_scored": len(live), "n_uncertain": n_unc,
                    "uncertain_share": _rate(n_unc, len(live)),
                    "n_known_right": right_n,
                    "equivalence_accuracy": _rate(right_ok, right_n),
                    "n_errored": n_errored, "n_missing": n_missing,
                })
    return table


def choose_thresholds(table: list[dict]) -> tuple[float, float] | None:
    """Among pairs where every task meets MAX_FALSE_PASS, take the least pooled uncertain
    share; ties go to the higher `high`, then the lower `low`. An undefined rate fails."""
    pairs: dict[tuple[float, float], list[dict]] = {}
    for row in table:
        pairs.setdefault((row["high"], row["low"]), []).append(row)
    best_key = best = None
    for (high, low), rows in pairs.items():
        if any(r["false_pass_rate"] is None or r["false_pass_rate"] > MAX_FALSE_PASS for r in rows):
            continue
        scored = sum(r["n_scored"] for r in rows)
        if not scored:
            continue
        key = (Fraction(sum(r["n_uncertain"] for r in rows), scored), -high, low)
        if best_key is None or key < best_key:
            best_key, best = key, (high, low)
    return best


def second_judge_false_pass(cases: list[dict], second_records: list[dict]) -> dict:
    """Per task and fault type (plus 'all'): known-wrong cases the second judge passed."""
    by_id = _index(second_records)
    out: dict[str, dict] = {}
    for c in cases:
        if c["kind"] != "known_wrong":
            continue
        r = by_id.get(c["item_id"])
        per_task = out.setdefault(c["task"], {})
        cells = [per_task.setdefault(c["fault_type"], {"n": 0, "false_pass": 0}),
                 per_task.setdefault("all", {"n": 0, "false_pass": 0, "n_errored": 0, "n_missing": 0})]
        if r is None:
            cells[1]["n_missing"] += 1
            continue
        if r.get("error") or r.get("decision") is None:
            cells[1]["n_errored"] += 1
            continue
        for cell in cells:
            cell["n"] += 1
            cell["false_pass"] += r["decision"] == "pass"
    for per_task in out.values():
        for cell in per_task.values():
            cell["false_pass_rate"] = _rate(cell["false_pass"], cell["n"])
    return out


# ---- CLI -------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _under(root: Path, value: str, *parts: str) -> Path | None:
    """Resolve `value` against root; accept only root/<parts...>/..."""
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        rel = resolved.relative_to((root / parts[0]).resolve()).parts
    except ValueError:
        return None
    return resolved if rel and rel[0].startswith(parts[1]) else None


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", default=DEFAULT_CASES)
    p.add_argument("--jev-records", default=DEFAULT_JEV)
    p.add_argument("--second-records", default=DEFAULT_SECOND)
    p.add_argument("--out", default=DEFAULT_OUT, help="output dir, must start with runs/p14-")
    p.add_argument("--protocol", default=DEFAULT_PROTOCOL, help="must be under configs/phase1/")
    p.add_argument("--new-version", action="store_true",
                   help="write semantic-protocol-v2.json instead of refusing to overwrite")
    return p.parse_args(argv)


def _resolve_input(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def main(argv=None, root: Path = ROOT) -> int:
    args = _parse(argv)
    out_dir = _under(root, args.out, "runs", "p14-")
    if out_dir is None:
        print(f"error: --out must be under runs/p14-*: {args.out}", file=sys.stderr)
        return 2
    proto = Path(args.protocol)
    proto = (proto if proto.is_absolute() else root / proto).resolve()
    try:
        proto.relative_to((root / "configs" / "phase1").resolve())
    except ValueError:
        print(f"error: --protocol must be under configs/phase1/: {args.protocol}", file=sys.stderr)
        return 2
    if args.new_version:
        proto = proto.with_name(proto.stem + "-v2" + proto.suffix)

    cases_path = _resolve_input(root, args.cases)
    jev_path = _resolve_input(root, args.jev_records)
    second_path = _resolve_input(root, args.second_records)
    missing = [str(p) for p in (cases_path, jev_path, second_path) if not p.is_file()]
    if missing:
        print("error: missing input file(s): " + ", ".join(missing), file=sys.stderr)
        return 2

    cases = _read_jsonl(cases_path)
    jev_records = _read_jsonl(jev_path)
    second_records = _read_jsonl(second_path)
    table = threshold_table(cases, jev_records)
    second = second_judge_false_pass(cases, second_records)
    chosen = choose_thresholds(table)

    seed = DEFAULT_SEED
    manifest = cases_path.with_name("manifest.json")
    if manifest.is_file():
        seed = json.loads(manifest.read_text(encoding="utf-8")).get("seed", seed)
    if seed == DEFAULT_SEED and not (manifest.is_file() and "seed" in json.loads(
            manifest.read_text(encoding="utf-8"))):
        print(f"WARNING: no seed in {manifest}; using default {DEFAULT_SEED}", file=sys.stderr)
    cases_sha = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    case_ids = {c["item_id"] for c in cases}
    models = sorted({r["judge_model_resolved"] for r in jev_records
                     if r["item_id"] in case_ids and r.get("judge_model_resolved")
                     and not _errored(r)})
    if len(models) > 1:
        print(f"WARNING: Jev records disagree on resolved model: {models}", file=sys.stderr)

    if chosen is not None and proto.exists():
        print(f"error: {proto} already exists; pass --new-version to write a v2 file "
              f"(nothing written)", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "calibration.json", {
        "grid_high": list(GRID_HIGH), "grid_low": list(GRID_LOW), "max_false_pass": MAX_FALSE_PASS,
        "chosen": list(chosen) if chosen else None, "calibration_seed": seed,
        "calibration_set_sha256": cases_sha, "jev_model_resolved": models,
        "table": table, "second_judge_false_pass": second,
    })
    if chosen is None:
        print(f"no (high, low) pair keeps every task's false-pass rate <= {MAX_FALSE_PASS}; "
              f"no protocol written (see {out_dir / 'calibration.json'})", file=sys.stderr)
        return 1
    high, low = chosen
    chosen_rows = [r for r in table if (r["high"], r["low"]) == chosen]
    proto.parent.mkdir(parents=True, exist_ok=True)
    write_json(proto, {
        "high": high, "low": low, "protocol_hash": protocol_hash(high, low),
        "request_hash": {j: {t: request_hash(j, t) for t in TASKS} for j in JUDGES},
        "jev_model_resolved": models, "second_model": SECOND_MODEL,
        "calibration_seed": seed, "calibration_set_sha256": cases_sha,
        "counts": {r["task"]: {k: r[k] for k in ("n_known_wrong", "n_false_pass", "n_known_right",
                                                  "n_scored", "n_uncertain", "n_errored", "n_missing")}
                   for r in chosen_rows},
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    print(f"froze high={high} low={low} -> {proto}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
