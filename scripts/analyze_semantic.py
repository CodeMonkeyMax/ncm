"""Semantic pass-within-K analysis for the P1.4a pilot (inputs 0-24, 64 candidates each).

Per task and K in (1, 4, 16, 64) it reports, with input-level bootstrap 95% intervals
(same function and seeding scheme as analyze_phase1):

- lexical_oracle: best-of-first-k of the reference metric (XSum rougeL, WMT14 sentence chrF)
- jev_scored: any of the first k candidates has a Jev decision of "pass" (Jev-scored)
- judge_resolved: Jev, with uncertain or errored items replaced by a confident second-judge
  decision from the uncertain stage (judge-resolved). Confident Jev verdicts are never changed.
- reference_equivalent: any of the first k covers the reference without unsupported claims
  (p_equivalent >= high and p_material_error <= low)

Uncertain, errored, skipped and missing items never count as passes. Local only: no network
calls, no held-out text is read or written (item ids, probabilities and decisions only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from analyze_phase1 import _per_candidate_metrics, bootstrap_mean_interval, write_json
from audit_sample import build_review_queue, read_records, reweighted_disagreement
from calibrate_thresholds import GRID_HIGH, GRID_LOW
from judge_jev import PILOT_INPUT_IDS, PILOT_RUNS, ROOT, STAGE_INPUT_IDS, resolve_out
from semantic_protocol import check_thresholds, decide_jev, load_frozen_protocol

K_VALUES = (1, 4, 16, 64)
LEXICAL_KEY = {"xsum": "rougeL", "wmt14": "sentence_chrf"}
TASKS = ("xsum", "wmt14")
BOOTSTRAP_SAMPLES = 5000
BOOTSTRAP_SEED = 20261112  # analyze_phase1 default
CURVE_NAMES = ("lexical_oracle", "jev_scored", "judge_resolved", "reference_equivalent")
STATUSES = ("pass", "fail", "uncertain", "errored", "skipped", "missing")
LABELS = {"jev_scored": "Jev-scored", "judge_resolved": "judge-resolved",
          "owner_reviewed": "owner-reviewed"}
NOT_AVAILABLE = {"status": "not available"}
EXPECTED_INPUTS = tuple(PILOT_INPUT_IDS)
EXPECTED_CANDIDATES = 64
UNITS = {"lexical_oracle": "metric points (0-100 scale)", "jev_scored": "rate (0-1)",
         "judge_resolved": "rate (0-1)", "reference_equivalent": "rate (0-1)"}


class AnalysisInputError(ValueError):
    """An input does not have the expected shape; the message names the task and input."""


def _defaults(root: Path) -> dict[str, Path]:
    return {
        "protocol": root / "configs" / "phase1" / "semantic-protocol.json",
        "jev_records": root / "runs" / "p14-jev-pilot-v1" / "records.jsonl",
        "second_uncertain": root / "runs" / "p14-second-uncertain-v1" / "records.jsonl",
        "second_audit": root / "runs" / "p14-second-audit-v1" / "records.jsonl",
        "audit_sample": root / "runs" / "p14-audit-v1" / "sample.jsonl",
        "queue": root / "runs" / "p14-audit-v1" / "queue.json",
        "verdicts": root / "runs" / "p14-review-v1" / "verdicts.jsonl",
        "calibration": root / "runs" / "p14-calibration-v1" / "calibration.json",
        "jev_calibration": root / "runs" / "p14-jev-calibration-v1" / "records.jsonl",
        "second_calibration": root / "runs" / "p14-second-calibration-v1" / "records.jsonl",
        "out": root / "runs" / "p14-semantic-analysis-v1",
    }


DEFAULTS = _defaults(ROOT)


# ---- decisions ---------------------------------------------------------------------

def pass_within_k(decisions_by_input: dict[int, list[str]], k: int) -> dict[int, float]:
    """1.0 if any of the first k decisions is "pass", else 0.0. Lists are rank-ordered."""
    result: dict[int, float] = {}
    for input_id, decisions in decisions_by_input.items():
        if len(decisions) < k:
            raise ValueError(f"input {input_id} has {len(decisions)} decisions, fewer than k={k}")
        result[input_id] = 1.0 if "pass" in decisions[:k] else 0.0
    return result


def jev_status(record: dict | None, high: float, low: float) -> str:
    """pass | fail | uncertain | errored | skipped | missing for one Jev record."""
    if record is None:
        return "missing"
    if record.get("skip_reason"):
        return "skipped"
    if (record.get("error") is not None or record.get("p_task_valid") is None
            or record.get("p_material_error") is None):
        return "errored"
    return decide_jev(record["p_task_valid"], record["p_material_error"], high, low)


def jev_decisions(ids: list[str], jev_by_id: dict, high: float, low: float) -> list[str]:
    return [jev_status(jev_by_id.get(i), high, low) for i in ids]


def judge_resolved_decisions(ids: list[str], jev_by_id: dict, second_by_id: dict,
                             high: float, low: float) -> list[str]:
    """Jev status, replaced by a confident second-judge decision only where Jev is
    uncertain or errored. Confident Jev verdicts are final."""
    out = []
    for item_id, status in zip(ids, jev_decisions(ids, jev_by_id, high, low)):
        if status in ("uncertain", "errored"):
            second = second_by_id.get(item_id)
            if (second is not None and second.get("error") is None
                    and second.get("decision") in ("pass", "fail")):
                status = second["decision"]
        out.append(status)
    return out


def reference_equivalent_decisions(ids: list[str], jev_by_id: dict, high: float,
                                   low: float) -> list[str]:
    """Covers the reference AND adds no unsupported claim.

    The equivalence question only asks whether the candidate keeps the reference's
    meaning, so a candidate that contains the reference plus an invented claim can
    score high on it. Additions are judged against the source by the material-error
    question, so both must hold: p_equivalent >= high and p_material_error <= low.
    """
    check_thresholds(high, low)
    out = []
    for item_id in ids:
        record = jev_by_id.get(item_id)
        usable = (record is not None and not record.get("skip_reason")
                  and record.get("error") is None and record.get("p_equivalent") is not None
                  and record.get("p_material_error") is not None)
        ok = usable and record["p_equivalent"] >= high and record["p_material_error"] <= low
        out.append("pass" if ok else "not_pass")
    return out


def _index(records: list[dict]) -> dict[str, dict]:
    """item_id -> record; a later successful record wins, an error never replaces a success."""
    latest: dict[str, dict] = {}
    for rec in records:
        old = latest.get(rec["item_id"])
        if old is None or rec.get("error") is None or old.get("error") is not None:
            latest[rec["item_id"]] = rec
    return latest


# ---- pools and lexical oracle ------------------------------------------------------

def build_pools(items: list[dict]) -> dict[str, dict[int, list[str]]]:
    """{task: {input_id: [item_id by candidate_rank]}} from the judge item list."""
    grouped: dict[str, dict[int, list[tuple[int, str]]]] = {}
    for item in items:
        grouped.setdefault(item["task"], {}).setdefault(item["input_id"], []).append(
            (item["candidate_rank"], item["item_id"]))
    return {task: {i: [iid for _, iid in sorted(rows)] for i, rows in sorted(by_input.items())}
            for task, by_input in grouped.items()}


def lexical_from_run(task: str, run_dir: Path, input_ids) -> dict[str, float]:
    """candidate_id -> rougeL (xsum) or sentence chrF (wmt14), via analyze_phase1's metric."""
    from metrics import read_jsonl, validate_records
    wanted = set(input_ids)
    rows = {name: [r for r in read_jsonl(Path(run_dir) / f"{name}.jsonl") if r.get("input_id") in wanted]
            for name in ("candidates", "references", "contexts")}
    _, ordered = validate_records(rows["candidates"], rows["references"], rows["contexts"])
    return {cid: m[LEXICAL_KEY[task]] for cid, m in _per_candidate_metrics(task, ordered).items()}


def lexical_oracle_by_input(pools: dict[int, list[str]], lexical: dict[str, float],
                            k: int) -> dict[int, float]:
    result = {}
    for input_id, ids in pools.items():
        if len(ids) < k:
            raise ValueError(f"input {input_id} has {len(ids)} candidates, fewer than k={k}")
        result[input_id] = max(lexical[i] for i in ids[:k])
    return result


# ---- curves ------------------------------------------------------------------------

def _interval(values: list[float], seed: int, samples: int) -> dict[str, float]:
    return {"mean": sum(values) / len(values),
            **bootstrap_mean_interval(values, seed, samples)}


def curves(task: str, pools: dict[int, list[str]], jev_by_id: dict, second_by_id: dict,
           lexical: dict[str, float] | None, high: float, low: float, ks=K_VALUES,
           bootstrap_samples: int = BOOTSTRAP_SAMPLES, bootstrap_seed: int = BOOTSTRAP_SEED,
           metrics: tuple[str, ...] = CURVE_NAMES) -> dict[str, dict]:
    """{str(k): {curve: {mean, lower_95, upper_95}, share_pools_with_uncertain, ...}}.

    Bootstrap resamples inputs. Seed per point is bootstrap_seed + k + curve_index,
    the analyze_phase1 scheme. lexical_oracle is skipped when no lexical scores are given."""
    inputs = sorted(pools)
    jev = {i: jev_decisions(pools[i], jev_by_id, high, low) for i in inputs}
    resolved = {i: judge_resolved_decisions(pools[i], jev_by_id, second_by_id, high, low)
                for i in inputs}
    equivalent = {i: reference_equivalent_decisions(pools[i], jev_by_id, high, low) for i in inputs}
    result: dict[str, dict] = {}
    for k in ks:
        series: dict[str, dict[int, float]] = {}
        if lexical is not None:
            series["lexical_oracle"] = lexical_oracle_by_input(
                {i: pools[i] for i in inputs}, lexical, k)
        series["jev_scored"] = pass_within_k(jev, k)
        series["judge_resolved"] = pass_within_k(resolved, k)
        series["reference_equivalent"] = pass_within_k(equivalent, k)
        point: dict[str, Any] = {}
        for index, name in enumerate(CURVE_NAMES):
            if name in metrics and name in series:
                point[name] = {"unit": UNITS[name],
                               **_interval([series[name][i] for i in inputs],
                                           bootstrap_seed + k + index, bootstrap_samples)}
        point["share_pools_with_uncertain"] = (
            sum("uncertain" in jev[i][:k] for i in inputs) / len(inputs))
        point["share_pools_with_errored"] = (
            sum("errored" in jev[i][:k] for i in inputs) / len(inputs))
        result[str(k)] = point
    return result


def threshold_sensitivity(task: str, pools: dict[int, list[str]], jev_by_id: dict,
                          high: float, low: float, ks=K_VALUES,
                          bootstrap_samples: int = BOOTSTRAP_SAMPLES,
                          bootstrap_seed: int = BOOTSTRAP_SEED,
                          grid_high=GRID_HIGH, grid_low=GRID_LOW) -> dict:
    """jev_scored pass-within-K at each axis neighbour of (high, low) on the grid."""
    def position(grid, value):
        return next((n for n, g in enumerate(grid) if math.isclose(g, value)), None)

    hi_pos, lo_pos = position(grid_high, high), position(grid_low, low)
    candidates: list[tuple[float, float]] = []
    note = None
    if hi_pos is None or lo_pos is None:
        note = "frozen (high, low) is not on the grid; no neighbours computed"
    else:
        for step in (-1, 1):
            if 0 <= hi_pos + step < len(grid_high):
                candidates.append((grid_high[hi_pos + step], low))
            if 0 <= lo_pos + step < len(grid_low):
                candidates.append((high, grid_low[lo_pos + step]))
    neighbours, skipped = [], []
    for n_high, n_low in candidates:
        if n_low >= n_high:
            skipped.append({"high": n_high, "low": n_low})
            continue
        neighbours.append({
            "high": n_high, "low": n_low,
            "curves": curves(task, pools, jev_by_id, {}, None, n_high, n_low, ks,
                             bootstrap_samples, bootstrap_seed, metrics=("jev_scored",)),
        })
    result = {"frozen": {"high": high, "low": low}, "neighbours": neighbours,
              "skipped_low_not_below_high": skipped}
    if note:
        result["note"] = note
    return result


# ---- review outcomes ---------------------------------------------------------------

def _second_decision(record: dict | None) -> str | None:
    if record is None or record.get("error") is not None:
        return None
    return record.get("decision")


ADJUSTED_ERROR_FORMULA = (
    "per task and judge J: n = reviewed queued items (confident disagreements) with an owner "
    "verdict of correct or error; n_against = those where the owner's verdict (correct = pass, "
    "error = fail) differs from J's decision; estimate = (n_against / n) x the task's reweighted "
    "audit disagreement rate (reweighted_disagreement.per_task[task].weighted_rate). It estimates "
    "the share of J's confident verdicts that are wrong where the judges disagree; errors on "
    "which both judges agree are not counted, so it is a lower bound. 'not available' when n = 0, "
    "the rate is absent, or the audit second-judge records are absent.")


def adjusted_confident_error(rows: list[dict], disagreement_by_task: dict | None) -> dict:
    """{task: {judge: {n, n_against, adjusted_confident_error, ...} or not available}}."""
    result: dict[str, Any] = {"formula": ADJUSTED_ERROR_FORMULA, "tasks": {}}
    for task in TASKS:
        decided = [r for r in rows if r["task"] == task and r["verdict"] in ("correct", "error")]
        rate = ((disagreement_by_task or {}).get(task) or {}).get("weighted_rate")
        per_judge = {}
        for judge, field in (("jev", "jev_decision"), ("second", "second_decision")):
            n = len(decided)
            against = sum(1 for r in decided
                          if r[field] != ("pass" if r["verdict"] == "correct" else "fail"))
            if disagreement_by_task is None:
                per_judge[judge] = dict(NOT_AVAILABLE, reason="audit second-judge records absent",
                                        n=n)
            elif n == 0:
                per_judge[judge] = dict(NOT_AVAILABLE, reason="no reviewed confident disagreements",
                                        n=0)
            elif rate is None:
                per_judge[judge] = dict(NOT_AVAILABLE, reason="no reweighted disagreement rate",
                                        n=n, n_against=against)
            else:
                per_judge[judge] = {
                    "n": n, "n_against": against, "owner_against_share": against / n,
                    "reweighted_disagreement_rate": rate,
                    "adjusted_confident_error": against / n * rate,
                    "note": f"based on n={n} reviewed items",
                }
        result["tasks"][task] = per_judge
    return result


def review_outcomes(queue: list[str] | None, verdicts: list[dict] | None,
                    sample: list[dict] | None, jev_by_id: dict, second_by_id: dict | None,
                    high: float, low: float, disagreement_by_task: dict | None = None) -> dict:
    """Owner verdicts joined with which judge each agreed with (computed here, never shown
    to the reviewer). The last verdict per item wins. Notes are not copied."""
    if queue is None or verdicts is None:
        return dict(NOT_AVAILABLE, reason="queue or review verdicts file absent",
                    adjusted_confident_error=dict(NOT_AVAILABLE, formula=ADJUSTED_ERROR_FORMULA))
    latest = {v["item_id"]: v for v in verdicts}
    have_second = second_by_id is not None
    rows, counts, verdict_counts = [], Counter(jev=0, second=0, neither=0), Counter()
    for item_id in queue:
        record = jev_by_id.get(item_id)
        jev_d = jev_status(record, high, low)
        second_d = _second_decision(second_by_id.get(item_id)) if have_second else None
        verdict = latest.get(item_id, {}).get("verdict")
        agreed = None
        if have_second and verdict in ("correct", "error"):
            right = "pass" if verdict == "correct" else "fail"
            hits = [name for name, d in (("jev", jev_d), ("second", second_d)) if d == right]
            agreed = hits[0] if len(hits) == 1 else ("both" if hits else "neither")
            counts[agreed] += 1
        if verdict:
            verdict_counts[verdict] += 1
        rows.append({"item_id": item_id, "task": record.get("task") if record else None,
                     "verdict": verdict, "jev_decision": jev_d, "second_decision": second_d,
                     "agreed_with": agreed})
    reviewed = sum(1 for r in rows if r["verdict"])
    result = {
        "label": LABELS["owner_reviewed"],
        "queued": len(queue), "reviewed": reviewed, "unreviewed": len(queue) - reviewed,
        "verdict_counts": dict(verdict_counts),
        "agreed_with_counts": (dict(counts) if have_second else dict(
            NOT_AVAILABLE, reason="audit second-judge records absent; agreement cannot be computed")),
        "items": rows,
        "sample_size_note": (f"owner-reviewed outcomes rest on a small sample ({reviewed} "
                             "reviewed items); read them as indicative, not as a rate estimate"),
    }
    result["adjusted_confident_error"] = adjusted_confident_error(
        rows, disagreement_by_task if have_second else None)
    if not have_second:
        result["disagreements_left_out_by_cap"] = dict(
            NOT_AVAILABLE, reason="audit second-judge records absent")
    elif sample is None:
        result["disagreements_left_out_by_cap"] = dict(
            NOT_AVAILABLE, reason="audit sample absent; cannot recover capped disagreements")
    else:
        jev_decisions_by_id = {r["item_id"]: jev_status(jev_by_id.get(r["item_id"]), high, low)
                               for r in sample}
        everything = build_review_queue(sample, jev_decisions_by_id, second_by_id, cap=10 ** 9)
        task_of = {r["item_id"]: r["task"] for r in sample}
        left = Counter(task_of[i] for i in everything if i not in set(queue))
        result["disagreements_left_out_by_cap"] = dict(left)
    return result


# ---- spend -------------------------------------------------------------------------

def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


PROBE_STAGES = ("p14-jev-probe-v1", "p14-second-probe-v1")


def spend_summary(paths: list[Path], optional_paths: list[Path] = ()) -> dict:
    """Spend from each stage's cache.jsonl (judge_cache format): every line is one paid
    attempt, retried errors included, as in judge_cache.spent_from_cache. Per stage (cache
    directory name, plus ":split" for cache-split.jsonl) and per judge: requests (lines that
    called the API, so reused-from and skipped records are excluded), tokens, USD, latency
    mean and p95 where present. optional_paths (probe stages, split caches) are included
    when present and never listed as not available. Probe stages and split caches carry
    probe: true; their spend is real and counts in per_judge."""
    stages: dict[str, dict] = {}
    per_judge: dict[str, dict] = {}
    unavailable = []
    present_optional = [Path(p) for p in optional_paths if Path(p).is_file()]
    for path in [*map(Path, paths), *present_optional]:
        if not path.is_file():
            unavailable.append(str(path))
            continue
        stage = path.parent.name + (":split" if path.name == "cache-split.jsonl" else "")
        if stage in stages:
            continue
        records = _read_jsonl(path)
        judge = next((r["judge"] for r in records if r.get("judge")),
                     "jev" if "jev" in stage else "second")
        sent = [r for r in records if not r.get("reused_from") and not r.get("skip_reason")]
        latencies = [r["latency_s"] for r in sent if r.get("latency_s") is not None]
        entry = {
            "judge": judge, "source": path.name, "lines": len(records), "requests": len(sent),
            "reused_records": sum(1 for r in records if r.get("reused_from")),
            "skipped_records": sum(1 for r in records if r.get("skip_reason")),
            "errored_requests": sum(1 for r in sent if r.get("error") is not None),
            "input_tokens": sum(r.get("input_tokens") or 0 for r in sent),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in sent),
            "cost_usd": sum(r.get("cost_usd") or 0.0 for r in records),
            "latency_mean_s": sum(latencies) / len(latencies) if latencies else None,
            "latency_p95_s": _p95(latencies) if latencies else None,
            "probe": path.parent.name in PROBE_STAGES or path.name == "cache-split.jsonl",
        }
        stages[stage] = entry
        total = per_judge.setdefault(judge, {"requests": 0, "input_tokens": 0,
                                             "output_tokens": 0, "cost_usd": 0.0})
        for key in total:
            total[key] += entry[key]
    return {"stages": stages, "per_judge": per_judge, "not_available": unavailable}


# ---- assembly ----------------------------------------------------------------------

def analyze(*, pools: dict[str, dict[int, list[str]]], jev_records: list[dict],
            second_uncertain: list[dict], second_audit: list[dict] | None,
            lexical: dict[str, float], high: float, low: float,
            bootstrap_samples: int = BOOTSTRAP_SAMPLES, bootstrap_seed: int = BOOTSTRAP_SEED,
            ks=K_VALUES, sample: list[dict] | None = None, queue: list[str] | None = None,
            verdicts: list[dict] | None = None, input_ids=PILOT_INPUT_IDS) -> dict:
    jev_by_id = _index(jev_records)
    uncertain_by_id = _index(second_uncertain)  # the only second-judge records used to resolve
    audit_by_id = _index(second_audit) if second_audit is not None else None
    result: dict[str, Any] = {
        "schema_version": 1,
        "labels": dict(LABELS),
        "protocol": {"high": high, "low": low},
        "pilot": {"input_ids": list(input_ids), "ks": list(ks)},
        "bootstrap": {"method": "input-level resampling, analyze_phase1.bootstrap_mean_interval",
                      "samples": bootstrap_samples, "seed": bootstrap_seed,
                      "seed_per_point": "seed + k + curve_index"},
        "rules": {
            "jev_scored": "only a Jev decision of pass counts; uncertain, errored, skipped and "
                          "missing count as not-pass",
            "judge_resolved": "Jev decision, replaced by a confident (pass or fail) second-judge "
                              "decision from the uncertain stage only where Jev is uncertain or "
                              "errored; confident Jev verdicts and audit records never override",
            "reference_equivalent": "covers the reference without unsupported claims: "
                                    "p_equivalent >= high and p_material_error <= low; "
                                    "null, error or skip is not-pass",
        },
        "tasks": {},
    }
    for task in sorted(pools):
        task_pools = pools[task]
        ids = [i for ids_ in task_pools.values() for i in ids_]
        statuses = Counter(jev_status(jev_by_id.get(i), high, low) for i in ids)
        missing = [i for i in ids if i not in jev_by_id]
        result["tasks"][task] = {
            "lexical_metric": LEXICAL_KEY.get(task),
            "inputs": len(task_pools),
            "candidates_per_input": sorted({len(v) for v in task_pools.values()}),
            "jev_status_counts": {s: statuses.get(s, 0) for s in STATUSES},
            "missing_items": {"count": len(missing), "first_50": missing[:50]},
            "second_uncertain_records": sum(1 for i in ids if i in uncertain_by_id),
            "curves": curves(task, task_pools, jev_by_id, uncertain_by_id, lexical, high, low,
                             ks, bootstrap_samples, bootstrap_seed),
            "threshold_sensitivity": threshold_sensitivity(
                task, task_pools, jev_by_id, high, low, ks, bootstrap_samples, bootstrap_seed),
        }
    if sample is not None and audit_by_id is not None:
        result["reweighted_disagreement"] = reweighted_disagreement(sample, audit_by_id)
    else:
        result["reweighted_disagreement"] = dict(NOT_AVAILABLE,
                                                 reason="audit sample or audit second-judge records absent")
    rw = result["reweighted_disagreement"]
    result["review_outcomes"] = review_outcomes(
        queue, verdicts, sample, jev_by_id, audit_by_id, high, low,
        disagreement_by_task=rw.get("per_task") if "per_task" in rw else None)
    return result


# ---- CLI ---------------------------------------------------------------------------

def validate_pools(pools: dict, input_ids=None, candidates: int | None = None, tasks=TASKS) -> None:
    """Every task needs the expected inputs, each with the expected candidate count."""
    input_ids = EXPECTED_INPUTS if input_ids is None else input_ids
    candidates = EXPECTED_CANDIDATES if candidates is None else candidates
    for task in tasks:
        if task not in pools:
            raise AnalysisInputError(f"task {task}: no pilot items found")
        missing = sorted(set(input_ids) - set(pools[task]))
        if missing:
            raise AnalysisInputError(f"task {task}: missing input(s) {missing}; "
                                     f"expected {len(input_ids)} inputs")
        extra = sorted(set(pools[task]) - set(input_ids))
        if extra:
            raise AnalysisInputError(f"task {task}: unexpected input(s) {extra}")
        for input_id in sorted(pools[task]):
            if len(pools[task][input_id]) != candidates:
                raise AnalysisInputError(
                    f"task {task}, input {input_id}: {len(pools[task][input_id])} candidates, "
                    f"expected {candidates}")


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def stale_request_records(records: list[dict], judge: str, protocol: dict) -> tuple[int, int]:
    """(records whose request_hash differs from the protocol's request_hash[judge][task],
    records checked). A missing hash or an unknown task is a mismatch."""
    frozen = (protocol.get("request_hash") or {}).get(judge) or {}
    bad = sum(1 for r in records
              if r.get("request_hash") is None or r.get("request_hash") != frozen.get(r.get("task")))
    return bad, len(records)


def _parse(argv, root: Path = ROOT):
    defaults = _defaults(root)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(defaults["out"]), help="output dir, must start with runs/p14-")
    for flag, key in (("protocol", "protocol"), ("jev-records", "jev_records"),
                      ("second-uncertain", "second_uncertain"), ("second-audit", "second_audit"),
                      ("audit-sample", "audit_sample"), ("queue", "queue"),
                      ("verdicts", "verdicts"), ("calibration", "calibration"),
                      ("jev-calibration-records", "jev_calibration"),
                      ("second-calibration-records", "second_calibration")):
        p.add_argument(f"--{flag}", default=str(defaults[key]))
    p.add_argument("--allow-missing", action="store_true",
                   help="analyze even if Jev pilot records miss expected items (they count as not-pass)")
    p.add_argument("--stage", choices=tuple(STAGE_INPUT_IDS), default="pilot",
                   help="held-out item set to analyze (default pilot: inputs 0-24)")
    p.add_argument("--task", choices=("xsum", "wmt14", "both"), default="both")
    p.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    return p.parse_args(argv)


def _resolve_out(value: str, root: Path) -> Path | None:
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        parts = resolved.relative_to((root / "runs").resolve()).parts
    except ValueError:
        return None
    return resolved if parts and parts[0].startswith("p14-") else None


def load_pilot(tasks=TASKS, input_ids=PILOT_INPUT_IDS) -> tuple[dict, dict]:
    """(pools, lexical) from the frozen pilot runs, via the item loader. No tokenizer needed:
    only ids and ranks are used, so the source decoder is a stub."""
    from semantic_inputs import load_judge_items, verify_frozen
    items: list[dict] = []
    lexical: dict[str, float] = {}
    for task in tasks:
        verify_frozen(PILOT_RUNS[task])
        items += load_judge_items(PILOT_RUNS[task], input_ids, lambda token_ids: "")
        lexical.update(lexical_from_run(task, PILOT_RUNS[task], input_ids))
    return build_pools(items), lexical


def main(argv=None, root: Path = ROOT) -> int:
    args = _parse(argv, root)
    out = _resolve_out(args.out, root)
    if out is None:
        return _fail(f"refusing --out {args.out}: must resolve to <repo>/runs/p14-<name>[/...]")
    required = (("protocol", args.protocol), ("Jev pilot records", args.jev_records),
                ("second-judge uncertain records", args.second_uncertain),
                ("calibration.json", args.calibration))
    for label, path in required:
        if not Path(path).is_file():
            return _fail(f"required input not found: {label}: {path}")
    protocol, problem = load_frozen_protocol(args.protocol, "jev", TASKS)
    if problem is None:
        protocol, problem = load_frozen_protocol(args.protocol, "second", TASKS)
    if protocol is None:
        return _fail(f"{problem}; refusing to analyze")
    high, low = protocol["high"], protocol["low"]
    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    chosen = calibration.get("chosen")
    if chosen is None or not (math.isclose(chosen[0], high) and math.isclose(chosen[1], low)):
        return _fail(f"protocol (high={high}, low={low}) differs from calibration.json "
                     f"chosen={chosen}; refusing to analyze")
    if problem:
        return _fail(f"{problem}; refusing to analyze")

    def optional(path, loader):
        return loader(Path(path)) if Path(path).is_file() else None

    jev_records = _read_jsonl(args.jev_records)
    second_uncertain = _read_jsonl(args.second_uncertain)
    second_audit = optional(args.second_audit, _read_jsonl)
    stale = {label: stale_request_records(records, judge, protocol)
             for label, judge, records in (("Jev pilot", "jev", jev_records),
                                           ("second-judge uncertain", "second", second_uncertain),
                                           ("second-judge audit", "second", second_audit or []))}
    if any(bad for bad, _ in stale.values()):
        counts = ", ".join(f"{label}: {bad} of {total}" for label, (bad, total) in stale.items())
        return _fail(f"records were made with a request_hash that differs from the frozen "
                     f"protocol's ({counts}); refusing to analyze")

    tasks = TASKS if args.task == "both" else (args.task,)
    # The pilot keeps its module-level expectation (tests narrow it); other stages use their ids.
    input_ids = EXPECTED_INPUTS if args.stage == "pilot" else tuple(STAGE_INPUT_IDS[args.stage])
    pools, lexical = load_pilot(tasks, input_ids)
    try:
        validate_pools(pools, input_ids, tasks=tasks)
    except AnalysisInputError as exc:
        return _fail(f"pilot pools have the wrong shape: {exc}")
    have = {r["item_id"] for r in jev_records}
    missing = {task: sum(1 for ids in pools[task].values() for i in ids if i not in have)
               for task in tasks}
    if any(missing.values()) and not args.allow_missing:
        return _fail(f"Jev pilot records are missing expected items (per task: {missing}); "
                     "finish the Jev pilot stage, or pass --allow-missing to analyze anyway")
    analysis = analyze(
        pools=pools, jev_records=jev_records,
        second_uncertain=second_uncertain,
        second_audit=second_audit, lexical=lexical,
        high=high, low=low, bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        sample=optional(args.audit_sample, _read_jsonl),
        queue=optional(args.queue, lambda p: json.loads(p.read_text(encoding="utf-8"))),
        verdicts=optional(args.verdicts, _read_jsonl), ks=K_VALUES, input_ids=input_ids)
    analysis["protocol"]["protocol_hash"] = protocol.get("protocol_hash")
    analysis["calibration"] = {
        "chosen": chosen,
        "max_false_pass": calibration.get("max_false_pass"),
        "calibration_set_sha256": calibration.get("calibration_set_sha256"),
        "jev_false_pass_table": calibration.get("table"),
        "second_judge_false_pass": calibration.get("second_judge_false_pass"),
    }
    # Spend comes from each stage's cache (one line per paid attempt), next to its records file.
    stage_records = (args.jev_calibration_records, args.second_calibration_records,
                     args.jev_records, args.second_uncertain, args.second_audit)
    probe_dirs = [root / "runs" / name for name in PROBE_STAGES]
    analysis["spend"] = spend_summary(
        [Path(p).with_name("cache.jsonl") for p in stage_records],
        optional_paths=[d / "cache.jsonl" for d in probe_dirs]
        + [d / "cache-split.jsonl" for d in probe_dirs]
        + [Path(p).with_name("cache-split.jsonl") for p in stage_records])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "semantic-analysis.json", analysis)
    print(f"wrote {out / 'semantic-analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
