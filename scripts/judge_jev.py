"""Score judge items with Jev (TypeSafe System One): three typed questions per item.

Records carry probabilities (p_*) and no decision; thresholds are applied later.
Calls are cached (append-only) and bounded by a spend cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from typesafe_sdk import (
    TypeSafeAPIConnectionError,
    TypeSafeAPIError,
    TypeSafeAPIResponseValidationError,
    TypeSafeAPITimeoutError,
    TypeSafeAuthenticationError,
    TypeSafeError,
    TypeSafePermissionDeniedError,
)

from analyze_phase1 import write_json
from judge_cache import (
    JudgeCache, SpendCapReached, SpendMeter, jev_cost, spent_from_cache, stage_view, write_records,
)
from semantic_protocol import (
    JEV_MODEL, QUESTION_IDS, TASKS, _question_defs, jev_questions, jev_state, load_frozen_protocol,
    request_hash,
)

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_CASES = ROOT / "runs" / "p14-calibration-set-v2" / "cases.jsonl"
PILOT_RUNS = {
    "xsum": ROOT / "runs" / "p13-xsum-test200-k64-v1",
    "wmt14": ROOT / "runs" / "p13-wmt14-test200-k64-v1",
}
# P1.8: score another frozen WMT pool (a newer test year) through the same pipeline by
# naming its run directory under runs/. Item ids repeat across pools, so each pool needs
# its own output directories.
_WMT_POOL_OVERRIDE = os.environ.get("NCM_WMT14_POOL_RUN")
if _WMT_POOL_OVERRIDE:
    PILOT_RUNS["wmt14"] = ROOT / "runs" / _WMT_POOL_OVERRIDE
    print(f"NOTE: wmt14 judge pool is {PILOT_RUNS['wmt14']}", file=sys.stderr)
PILOT_INPUT_IDS = range(25)
# Held-out stages: the pilot (stage 2-3) and the full 200-input pool (stage 4). The full
# stage contains the pilot inputs, so its cache can be seeded from the pilot's cache.
STAGE_INPUT_IDS = {"pilot": PILOT_INPUT_IDS, "full": range(200)}
PROTOCOL_PATH = ROOT / "configs" / "phase1" / "semantic-protocol.json"
# Conservative: one token per 2 UTF-8 bytes. English BPE averages about 4 bytes
# per token and German about 3, so this overestimates and never undercounts.
BYTES_PER_TOKEN = 2
FATAL_ERRORS = (TypeSafeAuthenticationError, TypeSafePermissionDeniedError)
RECOVERABLE_ERRORS = (TypeSafeAPIError, TypeSafeAPIConnectionError, TypeSafeAPITimeoutError)


def estimate_cost(item: dict[str, Any], split_questions: bool = False) -> float:
    """Worst-case USD for one item: serialized state plus questions, bytes / 2."""
    blob = json.dumps({"state": jev_state(item), "questions": _question_defs(item["task"])},
                      ensure_ascii=False)
    tokens = math.ceil(len(blob.encode("utf-8")) / BYTES_PER_TOKEN)
    return jev_cost(tokens) * (len(QUESTION_IDS) if split_questions else 1)


def _safe_name(item_id: str) -> str:
    """Filesystem-safe and collision-free: readable stem plus a short hash of the id."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", item_id)[:100]
    return f"{stem}-{hashlib.sha256(item_id.encode('utf-8')).hexdigest()[:8]}"


def _base_record(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": item["item_id"], "task": item["task"], "input_id": item.get("input_id"),
        "candidate_rank": item.get("candidate_rank"), "judge": "jev",
        "request_hash": request_hash("jev", item["task"]),
        "judge_model_resolved": None, "p_equivalent": None, "p_task_valid": None,
        "p_material_error": None, "input_tokens": None, "cost_usd": 0.0, "latency_s": None,
        "request_id": None, "reused_from": None, "skip_reason": item.get("skip_reason"),
        "error": None, "payload_path": None,
    }


class MalformedResponse(Exception):
    pass


class EstimateExceeded(RuntimeError):
    """Actual cost of a call exceeded the estimate used for the cap check."""


def _call(client, item: dict[str, Any], split_questions: bool, acc: dict):
    """Send the request(s); fill `acc` as calls complete so a failure keeps what was billed.

    acc: tokens (known input tokens), unknown_calls (answered but usage unknown),
    ids, models. Returns probs. Raises API errors or MalformedResponse.
    """
    state, questions = jev_state(item), jev_questions(item["task"])
    groups = [{q: questions[q]} for q in QUESTION_IDS] if split_questions else [questions]
    probs = {}
    for group in groups:
        response = client.system_one(state=state, questions=group, model=JEV_MODEL)
        # The call returned, so it was billed. Count it before any parsing can fail.
        try:
            tokens = response.usage.input_tokens
        except (AttributeError, TypeSafeError):
            tokens = None
        if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
            acc["tokens"] += tokens
        else:
            acc["unknown_calls"] += 1
        try:
            # The SDK raises TypeSafeError when the request-id header is absent.
            request_id = response.request_id
        except (AttributeError, TypeSafeError):
            request_id = None
        if request_id is not None:
            acc["ids"].append(request_id)
        try:
            acc["models"].append(response.model)
            for qid in group:
                probs[qid] = float(response.answers[qid].noul)
        except (KeyError, AttributeError, ValueError, TypeError, TypeSafeError) as exc:
            raise MalformedResponse(f"{type(exc).__name__}: {exc}") from exc
    return probs


def score_with_jev(items, client, cache: JudgeCache, meter: SpendMeter, *,
                   payload_dir: Path | None = None, split_questions: bool = False) -> list[dict]:
    records: list[dict] = []
    by_dedupe: dict[tuple[str, str], dict] = {}

    def remember(item, record):
        key = item.get("dedupe_key")
        if key is not None and record["error"] is None and record["skip_reason"] is None:
            by_dedupe.setdefault((item["task"], key), record)

    for item in items:
        if item.get("skip_reason"):
            records.append(_base_record(item))
            continue
        rhash = request_hash("jev", item["task"])
        cached = cache.get(item["item_id"], "jev", rhash)
        if cached is not None:
            records.append(cached)
            remember(item, cached)
            continue
        record = _base_record(item)
        key = item.get("dedupe_key")
        original = by_dedupe.get((item["task"], key)) if key is not None else None
        if original is not None:
            for field in ("judge_model_resolved", "p_equivalent", "p_task_valid",
                          "p_material_error", "input_tokens", "request_id", "payload_path"):
                record[field] = original[field]
            record["reused_from"] = original["reused_from"] or original["item_id"]
            record["cost_usd"] = 0
            cache.put(record)
            records.append(record)
            continue

        estimate = estimate_cost(item, split_questions)
        if not meter.can_afford(estimate):
            error = SpendCapReached(
                f"cap ${meter.cap_usd:.4f} would be exceeded: spent ${meter.spent_usd:.6f}, "
                f"next item estimate ${estimate:.6f}")
            error.records = records
            raise error
        if payload_dir is not None:
            path = Path(payload_dir) / f"{_safe_name(item['item_id'])}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"model": JEV_MODEL, "state": jev_state(item),
                              "questions": _question_defs(item["task"]),
                              "split_questions": split_questions})
            record["payload_path"] = str(path)
        started = time.monotonic()
        acc = {"tokens": 0, "unknown_calls": 0, "ids": [], "models": []}
        per_call = estimate / (len(QUESTION_IDS) if split_questions else 1)
        probs = None
        try:
            probs = _call(client, item, split_questions, acc)
        except FATAL_ERRORS:
            raise
        except RECOVERABLE_ERRORS as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TypeSafeAPIResponseValidationError):
                # A success status with a body the SDK could not parse: billed, usage unknown.
                acc["unknown_calls"] += 1
            exc_id = getattr(exc, "request_id", None)
            if exc_id:
                acc["ids"].append(exc_id)
        except MalformedResponse as exc:
            record["error"] = f"malformed response: {exc}"
        record["latency_s"] = round(time.monotonic() - started, 3)
        # Bill every call that returned, even if a later call or the parsing failed.
        # A call whose usage is unknown is charged the per-call worst-case estimate.
        record["cost_usd"] = jev_cost(acc["tokens"]) + acc["unknown_calls"] * per_call
        record["input_tokens"] = acc["tokens"] if (acc["tokens"] or not acc["unknown_calls"]) else None
        record["request_id"] = ",".join(str(i) for i in acc["ids"]) or None
        if acc["models"]:
            record["resolved_models"] = list(acc["models"])
            distinct = list(dict.fromkeys(acc["models"]))
            record["judge_model_resolved"] = "|".join(map(str, distinct))
            if len(distinct) > 1 and record["error"] is None:
                record["error"] = f"resolved model differs between calls: {distinct}"
        if probs is not None:
            record.update(p_equivalent=probs["equivalent"], p_task_valid=probs["task_valid"],
                          p_material_error=probs["material_error"])
        meter.add(record["cost_usd"])
        exceeded = record["cost_usd"] > estimate * (1 + 1e-9) + 1e-12
        if split_questions:
            record["split_questions"] = True
        cache.put(record)
        records.append(record)
        remember(item, record)
        if exceeded:
            error = EstimateExceeded(
                f"{item['item_id']}: actual cost ${record['cost_usd']:.6f} exceeded the estimate "
                f"${estimate:.6f}; the cap check is no longer trustworthy, stopping")
            error.records = records
            raise error
    return records


def _round_robin(queues: list[list]) -> list:
    """Interleave queues: first of each, then second of each, and so on."""
    out: list = []
    depth = 0
    while any(depth < len(q) for q in queues):
        out += [q[depth] for q in queues if depth < len(q)]
        depth += 1
    return out


def select_items(items: list[dict], limit: int | None) -> list[dict]:
    """First `limit` items, round-robin across tasks first, then within each task across
    (kind, fault_type) groups (groups in first-appearance order). Returned in input order."""
    if limit is None:
        return list(items)
    by_task: dict[str, dict[tuple, list[dict]]] = {}
    for it in items:
        by_task.setdefault(it["task"], {}).setdefault(
            (it.get("kind"), it.get("fault_type")), []).append(it)
    per_task = [_round_robin(list(groups.values())) for groups in by_task.values()]
    picked = _round_robin(per_task)[:max(limit, 0)]
    chosen = {id(i) for i in picked}
    return [i for i in items if id(i) in chosen]


def load_items(stage: str, tasks: list[str], ids_only: bool = False) -> list[dict]:
    """Judge items of a stage. ids_only: pilot sources are not decoded (empty strings);
    enough for item ids, tasks, ranks and skip reasons."""
    if stage == "calibration":
        rows = [json.loads(line) for line in CALIBRATION_CASES.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return [r for r in rows if r["task"] in tasks]
    if stage not in STAGE_INPUT_IDS:
        raise ValueError(f"unknown stage {stage!r}")
    from semantic_inputs import gpt2_decoder, load_judge_items, verify_frozen
    if ids_only:
        decode = lambda token_ids: ""  # noqa: E731
    else:
        decode = gpt2_decoder() if "xsum" in tasks else None
    items: list[dict] = []
    for task in tasks:
        verify_frozen(PILOT_RUNS[task])
        items += load_judge_items(PILOT_RUNS[task], STAGE_INPUT_IDS[stage], decode)
    return items


def resolve_out(value: str) -> Path | None:
    """Resolve against the repo root; accept only <ROOT>/runs/p14-*/..."""
    path = Path(value)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    try:
        parts = resolved.relative_to((ROOT / "runs").resolve()).parts
    except ValueError:
        return None
    return resolved if parts and parts[0].startswith("p14-") else None


def make_client():
    """The live TypeSafe client; the SDK reads the key from the environment. Tests replace this."""
    from typesafe_sdk import TypeSafeClient
    return TypeSafeClient()


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--items", choices=("calibration", *STAGE_INPUT_IDS), required=True)
    p.add_argument("--task", choices=("xsum", "wmt14", "both"), required=True)
    p.add_argument("--out", required=True, help="output dir, must start with runs/p14-")
    p.add_argument("--cap-usd", type=float, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="score only N items (round-robin over groups)")
    p.add_argument("--split-questions", action="store_true",
                   help="send each question as its own request (probe only)")
    p.add_argument("--protocol", default=None,
                   help="frozen protocol checked before pilot scoring "
                        "(default configs/phase1/semantic-protocol.json)")
    return p.parse_args(argv)


def _resolve_input(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main(argv=None) -> int:
    args = _parse(argv)
    out = resolve_out(args.out)
    if out is None:
        print(f"refusing --out {args.out}: must resolve to <repo>/runs/p14-<name>[/...]", file=sys.stderr)
        return 2
    if not (args.cap_usd >= 0 and math.isfinite(args.cap_usd)):
        print("--cap-usd must be a finite non-negative number", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("--limit must be a positive integer", file=sys.stderr)
        return 2
    tasks = ["xsum", "wmt14"] if args.task == "both" else [args.task]
    if args.items != "calibration":  # held-out scoring is gated by the freeze; calibration is not
        protocol_path = _resolve_input(args.protocol) if args.protocol else PROTOCOL_PATH
        _, problem = load_frozen_protocol(protocol_path, "jev", tasks)
        if problem and not args.dry_run:
            print(f"refusing to score held-out pilot items: {problem}", file=sys.stderr)
            return 2
        if problem:
            print(f"WARNING: the freeze guard would refuse a real run: {problem}", file=sys.stderr)
    items = select_items(load_items(args.items, tasks), args.limit)
    cache_name = "cache-split.jsonl" if args.split_questions else "cache.jsonl"
    cache = JudgeCache(out / cache_name)
    meter = SpendMeter(cap_usd=args.cap_usd, spent_usd=spent_from_cache(cache))

    live = [i for i in items if not i.get("skip_reason")]
    unique = {(i["task"], i["dedupe_key"]) if i.get("dedupe_key") is not None else ("id", i["item_id"])
              for i in live}
    cached = [i for i in live if cache.get(i["item_id"], "jev", request_hash("jev", i["task"]))]
    seen, todo = set(), []
    cached_ids = {i["item_id"] for i in cached}
    for i in live:
        k = (i["task"], i["dedupe_key"]) if i.get("dedupe_key") is not None else ("id", i["item_id"])
        if i["item_id"] in cached_ids or k in seen:
            seen.add(k)
            continue
        seen.add(k)
        todo.append(i)
    estimate = sum(estimate_cost(i, args.split_questions) for i in todo)
    summary = (f"items={len(items)} skipped={len(items) - len(live)} unique_texts={len(unique)} "
               f"cached={len(cached)} to_send={len(todo)} estimated_cost_usd={estimate:.6f} "
               f"spent_so_far_usd={meter.spent_usd:.6f} cap_usd={args.cap_usd}")
    print(summary)
    if args.limit is not None:
        for i in items:
            print(f"  item {i['item_id']} task={i['task']} kind={i.get('kind', '-')} "
                  f"fault={i.get('fault_type', '-')}")
    if args.dry_run:
        return 0

    client = make_client()
    status = 0
    try:
        records = score_with_jev(items, client, cache, meter, payload_dir=out / "payloads",
                                 split_questions=args.split_questions)
    except (SpendCapReached, EstimateExceeded) as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        records = exc.records
        status = 3 if isinstance(exc, SpendCapReached) else 4
    except BaseException:
        try:  # keep the stage view in step with what was billed, without masking the error
            _write_stage(args, out, cache)
        except Exception as rebuild_error:
            print(f"WARNING: stage records not rebuilt: {rebuild_error!r}", file=sys.stderr)
        raise
    print(f"this run: {len(records)} records ({sum(1 for r in records if r['error'])} errors)")
    _write_stage(args, out, cache)
    print(f"spent_usd={meter.spent_usd:.6f}")
    return status


def _write_stage(args, out: Path, cache: JudgeCache) -> None:
    """records.jsonl is the whole stage, rebuilt from the cache over the stage's full item
    set (both tasks, no --limit), so a per-task or --limit run never shrinks it."""
    stage = stage_view(cache, load_items(args.items, list(TASKS), ids_only=True), "jev",
                       lambda i: request_hash("jev", i["task"]), _base_record)
    name = "records-split.jsonl" if args.split_questions else "records.jsonl"
    write_records(out / name, stage)
    errors = sum(1 for r in stage if r["error"])
    print(f"wrote {len(stage)} stage records ({errors} errors) to {out / name}")


if __name__ == "__main__":
    sys.exit(main())
