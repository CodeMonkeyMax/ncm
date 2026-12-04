"""Stratified audit sample of confident Jev verdicts, disagreement rates and review queue.

Per task, confident Jev verdicts fall into three strata: low_lexical_pass (a pass whose
lexical score is strictly below the median of its input), other_pass (including passes
with no lexical score) and fail. Rows carry item_id, task, stratum and weight only; no
text and no judge output. Local only: no network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from analyze_phase1 import _per_candidate_metrics, write_json
from judge_jev import PILOT_INPUT_IDS, PILOT_RUNS, ROOT, STAGE_INPUT_IDS, resolve_out
from semantic_protocol import check_thresholds, decide_jev

STRATA = ("low_lexical_pass", "other_pass", "fail")
LEXICAL_KEY = {"xsum": "rougeL", "wmt14": "sentence_chrf"}
DEFAULT_SEED = 20261203
DEFAULT_CAP = 30
PROTOCOL_PATH = ROOT / "configs" / "phase1" / "semantic-protocol.json"
DEFAULT_JEV_RECORDS = ROOT / "runs" / "p14-jev-pilot-v1" / "records.jsonl"
DEFAULT_SECOND_RECORDS = ROOT / "runs" / "p14-second-audit-v1" / "records.jsonl"
DEFAULT_OUT = ROOT / "runs" / "p14-audit-v1"


def _confident(record: dict, high: float, low: float) -> str | None:
    """'pass' or 'fail' for a usable, confident Jev record; None otherwise."""
    if record.get("error") is not None or record.get("skip_reason"):
        return None
    p_valid, p_error = record.get("p_task_valid"), record.get("p_material_error")
    if p_valid is None or p_error is None:
        return None
    decision = decide_jev(p_valid, p_error, high, low)
    return decision if decision in ("pass", "fail") else None


def _classify(jev_records: list[dict], lexical: dict[str, float], high: float, low: float):
    """Return {task: {stratum: [item_id, ...]}} (sorted) and {task: no-lexical pass count}."""
    scores: dict[tuple, list[float]] = {}
    for rec in jev_records:
        if rec["item_id"] in lexical:
            scores.setdefault((rec["task"], rec["input_id"]), []).append(lexical[rec["item_id"]])
    medians = {key: statistics.median(vals) for key, vals in scores.items()}
    strata: dict[str, dict[str, list[str]]] = {}
    no_lexical: dict[str, int] = {}
    for rec in jev_records:
        decision = _confident(rec, high, low)
        if decision is None:
            continue
        task = rec["task"]
        bucket = strata.setdefault(task, {s: [] for s in STRATA})
        if decision == "fail":
            stratum = "fail"
        elif rec["item_id"] not in lexical:
            stratum = "other_pass"
            no_lexical[task] = no_lexical.get(task, 0) + 1
        elif lexical[rec["item_id"]] < medians[(task, rec["input_id"])]:
            stratum = "low_lexical_pass"
        else:
            stratum = "other_pass"
        bucket[stratum].append(rec["item_id"])
    for bucket in strata.values():
        for ids in bucket.values():
            ids.sort()
    return strata, no_lexical


def stratum_populations(jev_records, lexical, high, low) -> dict[str, dict[str, int]]:
    strata, no_lexical = _classify(jev_records, lexical, high, low)
    return {task: {**{s: len(ids) for s, ids in bucket.items()},
                   "no_lexical_pass": no_lexical.get(task, 0)}
            for task, bucket in strata.items()}


def select_audit(jev_records: list[dict], lexical: dict[str, float], high: float, low: float,
                 seed: int, sizes=(50, 25, 25)) -> list[dict]:
    """Per-task stratified sample. weight = population / sampled; whole stratum -> weight 1."""
    strata, _ = _classify(jev_records, lexical, high, low)
    rows: list[dict] = []
    for task in sorted(strata):
        for stratum, size in zip(STRATA, sizes):
            ids = strata[task][stratum]
            if not ids:
                continue
            if len(ids) <= size:
                picked, weight = list(ids), 1
            else:
                rng = random.Random(f"{seed}|{task}|{stratum}")
                picked, weight = sorted(rng.sample(ids, size)), len(ids) / size
            rows += [{"item_id": i, "task": task, "stratum": stratum, "weight": weight}
                     for i in picked]
    return rows


def _decision(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("decision", value.get("jev_decision"))
    return value if isinstance(value, str) else None


def _jev_decision(row: dict, jev_by_id: dict | None = None) -> str:
    found = _decision((jev_by_id or {}).get(row["item_id"])) or row.get("jev_decision")
    return found or ("fail" if row["stratum"] == "fail" else "pass")


def _rate(rows: list[tuple[float, bool]]) -> dict:
    total = sum(w for w, _ in rows)
    return {
        "weighted_rate": sum(w for w, d in rows if d) / total if total else None,
        "disagreements": sum(1 for _, d in rows if d),
        "confident": len(rows),
    }


def reweighted_disagreement(sample: list[dict], second_by_id: dict) -> dict:
    """Rate of jev != second among items where the second judge is confident (pass/fail)."""
    confident: list[tuple[dict, bool]] = []
    errors = uncertain = missing = 0
    for row in sample:
        record = second_by_id.get(row["item_id"])
        if record is None:
            missing += 1
            continue
        decision = _decision(record)
        if isinstance(record, dict) and record.get("error") is not None:
            errors += 1
        elif decision in ("pass", "fail"):
            confident.append((row, _jev_decision(row) != decision))
        elif decision == "uncertain":
            uncertain += 1
        else:
            errors += 1
    overall = _rate([(r["weight"], d) for r, d in confident])
    result = {
        "weighted_rate": overall["weighted_rate"],
        "unweighted": {"disagreements": overall["disagreements"], "confident": overall["confident"]},
        "per_stratum": {}, "per_task": {},
        "second_errors": errors, "second_uncertain": uncertain, "second_missing": missing,
    }
    for key, field in (("per_stratum", "stratum"), ("per_task", "task")):
        for name in sorted({r[field] for r, _ in confident}):
            result[key][name] = _rate([(r["weight"], d) for r, d in confident if r[field] == name])
    return result


def build_review_queue(sample: list[dict], jev_by_id: dict, second_by_id: dict,
                       cap: int = DEFAULT_CAP, seed: int = DEFAULT_SEED) -> list[str]:
    """item_ids where both judges are confident and disagree; seeded pick, cap per task."""
    by_task: dict[str, list[str]] = {}
    for row in sample:
        jev_decision = _jev_decision(row, jev_by_id)
        second = _decision(second_by_id.get(row["item_id"]))
        record = second_by_id.get(row["item_id"])
        if isinstance(record, dict) and record.get("error") is not None:
            continue
        if jev_decision in ("pass", "fail") and second in ("pass", "fail") and jev_decision != second:
            by_task.setdefault(row["task"], []).append(row["item_id"])
    queue: list[str] = []
    for task in sorted(by_task):
        ids = sorted(set(by_task[task]))
        random.Random(f"{seed}|queue|{task}").shuffle(ids)
        queue += ids[:cap]
    random.Random(f"{seed}|queue-order").shuffle(queue)  # order reveals nothing about tasks
    return queue


# ---- local data loading -------------------------------------------------------

def read_records(path: Path) -> dict[str, dict]:
    """item_id -> record; a later successful record wins, an error never replaces a success."""
    latest: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        old = latest.get(rec["item_id"])
        if old is None or rec.get("error") is None or old.get("error") is not None:
            latest[rec["item_id"]] = rec
    return latest


def compute_lexical(tasks=("xsum", "wmt14"), input_ids=PILOT_INPUT_IDS) -> dict[str, float]:
    """candidate_id -> rougeL (xsum) or sentence_chrf (wmt14) from the frozen pilot runs."""
    from metrics import read_jsonl, validate_records
    from semantic_inputs import verify_frozen
    wanted = set(input_ids)
    scores: dict[str, float] = {}
    for task in tasks:
        run_dir = Path(PILOT_RUNS[task])
        verify_frozen(run_dir)
        rows = {name: [r for r in read_jsonl(run_dir / f"{name}.jsonl") if r.get("input_id") in wanted]
                for name in ("candidates", "references", "contexts")}
        _, ordered = validate_records(rows["candidates"], rows["references"], rows["contexts"])
        for cid, metrics in _per_candidate_metrics(task, ordered).items():
            scores[cid] = metrics[LEXICAL_KEY[task]]
    return scores


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output dir, must start with runs/p14-")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--queue", action="store_true", help="write queue.json from the second-judge audit records")
    p.add_argument("--cap", type=int, default=DEFAULT_CAP, help="review cap per task")
    p.add_argument("--jev-records", default=str(DEFAULT_JEV_RECORDS))
    p.add_argument("--second-records", default=str(DEFAULT_SECOND_RECORDS))
    p.add_argument("--protocol", default=str(PROTOCOL_PATH))
    p.add_argument("--force", action="store_true", help="redraw and overwrite an existing sample")
    p.add_argument("--stage", choices=tuple(STAGE_INPUT_IDS), default="pilot",
                   help="held-out item set the Jev records cover (default pilot)")
    p.add_argument("--task", choices=("xsum", "wmt14", "both"), default="both")
    p.add_argument("--allow-missing", action="store_true",
                   help="sample even if the Jev records miss expected pilot items")
    p.add_argument("--sizes", default="50,25,25",
                   help="per-task sample size for low_lexical_pass,other_pass,fail (default 50,25,25)")
    args = p.parse_args(argv)
    args.sizes = tuple(int(s) for s in args.sizes.split(","))
    if len(args.sizes) != len(STRATA) or min(args.sizes) < 1:
        p.error("--sizes needs three positive integers")
    return args


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def queue_report(queue: list[str], sample: list[dict], jev_by_id: dict, second: dict) -> dict:
    """Breakdown of the queue by task, stratum and direction (which judge said pass).
    Written to a file that is read only after the blind review; never printed."""
    row_of = {r["item_id"]: r for r in sample}
    cells: Counter = Counter()
    for item_id in queue:
        row = row_of[item_id]
        cells[(row["task"], row["stratum"], f"jev_{_jev_decision(row, jev_by_id)}",
               f"second_{_decision(second.get(item_id))}")] += 1
    return {
        "read_after_review": True,
        "queued_per_task": dict(Counter(row_of[i]["task"] for i in queue)),
        "queued_by_task_stratum_direction": [
            {"task": t, "stratum": s, "jev": j, "second": d, "count": n}
            for (t, s, j, d), n in sorted(cells.items())],
        "reweighted_disagreement": reweighted_disagreement(sample, second),
    }


def main(argv=None) -> int:
    args = _parse(argv)
    out = resolve_out(args.out)
    if out is None:
        return _fail(f"refusing --out {args.out}: must resolve to <repo>/runs/p14-<name>[/...]")
    for label, path in (("protocol", args.protocol), ("Jev records", args.jev_records)):
        if not Path(path).exists():
            return _fail(f"{label} not found: {path}")
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    high, low = protocol["high"], protocol["low"]
    try:
        check_thresholds(high, low)
    except ValueError as exc:
        return _fail(f"{args.protocol}: {exc}")
    jev_path = Path(args.jev_records)
    jev_sha = _sha256(jev_path)
    jev_records = list(read_records(jev_path).values())
    sample_path = out / "sample.jsonl"
    summary_path = out / "summary.json"
    if not args.queue:
        if sample_path.exists() and not args.force:
            return _fail(f"{sample_path} already exists; refusing to overwrite the audit sample "
                         "(pass --force to redraw it)")
        tasks = ("xsum", "wmt14") if args.task == "both" else (args.task,)
        # keys: every expected item of the stage (all inputs and ranks of the chosen tasks)
        lexical = compute_lexical(tasks, STAGE_INPUT_IDS[args.stage])
        jev_records = [r for r in jev_records if r["item_id"].split(":", 1)[0] in tasks]
        have = {r["item_id"] for r in jev_records}
        missing = Counter(item_id.split(":", 1)[0] for item_id in lexical if item_id not in have)
        if missing and not args.allow_missing:
            return _fail(f"Jev records are missing expected pilot items (per task: {dict(missing)}); "
                         "finish the Jev pilot stage, or pass --allow-missing")
        sample = select_audit(jev_records, lexical, high, low, args.seed, sizes=args.sizes)
        out.mkdir(parents=True, exist_ok=True)
        tmp = sample_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in sample), encoding="utf-8")
        tmp.replace(sample_path)
        populations = stratum_populations(jev_records, lexical, high, low)
        write_json(summary_path, {"seed": args.seed, "sizes": list(args.sizes),
                                  "populations": populations, "sampled": len(sample),
                                  "jev_records": str(jev_path), "jev_records_sha256": jev_sha})
        print(f"wrote {len(sample)} rows to {sample_path}")
        print(json.dumps(populations, indent=2))
        return 0
    if not sample_path.exists():
        return _fail(f"sample not found: {sample_path} (run without --queue first)")
    if not Path(args.second_records).exists():
        return _fail(f"second-judge records not found: {args.second_records}")
    stored = (json.loads(summary_path.read_text(encoding="utf-8")).get("jev_records_sha256")
              if summary_path.exists() else None)
    if stored != jev_sha:
        return _fail(f"the Jev records changed since the sample was drawn (sha256 {jev_sha} vs "
                     f"stored {stored} in {summary_path}); refusing to build the queue")
    sample = [json.loads(l) for l in sample_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    second = read_records(Path(args.second_records))
    jev_by_id = {r["item_id"]: _confident(r, high, low) for r in jev_records}
    queue = build_review_queue(sample, jev_by_id, second, cap=args.cap, seed=args.seed)
    write_json(out / "queue.json", queue)
    report = queue_report(queue, sample, jev_by_id, second)
    write_json(out / "queue-report.json", report)
    # Blind review: stdout shows only counts per task, nothing about strata or verdicts.
    print(f"queued {len(queue)} items for review: "
          + ", ".join(f"{t}={n}" for t, n in sorted(report["queued_per_task"].items())))
    print("details are in queue-report.json; read it after the review")
    return 0


if __name__ == "__main__":
    sys.exit(main())
