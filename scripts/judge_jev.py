"""Score judge items with Jev (TypeSafe System One): three typed questions per item.

Records carry probabilities (p_*) and no decision; thresholds are applied later.
Calls are cached (append-only) and bounded by a spend cap.
"""

from __future__ import annotations

import argparse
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
    TypeSafeAPITimeoutError,
    TypeSafeAuthenticationError,
    TypeSafePermissionDeniedError,
)

from analyze_phase1 import write_json
from judge_cache import JudgeCache, SpendCapReached, SpendMeter, jev_cost, spent_from_cache
from semantic_protocol import (
    JEV_MODEL, QUESTION_IDS, _question_defs, jev_questions, jev_state, request_hash,
)

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_CASES = ROOT / "runs" / "p14-calibration-set-v1" / "cases.jsonl"
PILOT_RUNS = {
    "xsum": ROOT / "runs" / "p13-xsum-test200-k64-v1",
    "wmt14": ROOT / "runs" / "p13-wmt14-test200-k64-v1",
}
PILOT_INPUT_IDS = range(25)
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
    return re.sub(r"[^A-Za-z0-9._-]", "_", item_id)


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


def _call(client, item: dict[str, Any], split_questions: bool):
    """Return (resolved_model, probs, tokens, request_ids). Raises on API errors."""
    state, questions = jev_state(item), jev_questions(item["task"])
    groups = [{q: questions[q]} for q in QUESTION_IDS] if split_questions else [questions]
    probs, tokens, ids, model = {}, 0, [], None
    for group in groups:
        response = client.system_one(state=state, questions=group, model=JEV_MODEL)
        model = response.model
        ids.append(response.request_id)
        tokens += response.usage.input_tokens or 0
        for qid in group:
            probs[qid] = float(response.answers[qid].noul)
    return model, probs, tokens, ids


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
        try:
            model, probs, tokens, ids = _call(client, item, split_questions)
        except FATAL_ERRORS:
            raise
        except RECOVERABLE_ERRORS as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        except (KeyError, AttributeError, ValueError) as exc:
            record["error"] = f"malformed response: {type(exc).__name__}: {exc}"
        else:
            record["latency_s"] = round(time.monotonic() - started, 3)
            record.update(judge_model_resolved=model, p_equivalent=probs["equivalent"],
                          p_task_valid=probs["task_valid"], p_material_error=probs["material_error"],
                          input_tokens=tokens, request_id=",".join(ids))
            record["cost_usd"] = jev_cost(tokens) if tokens else estimate
            meter.add(record["cost_usd"])
        if record["error"] is not None:
            record["latency_s"] = round(time.monotonic() - started, 3)
        if split_questions:
            record["split_questions"] = True
        cache.put(record)
        records.append(record)
        remember(item, record)
    return records


def select_items(items: list[dict], limit: int | None) -> list[dict]:
    """First `limit` items, taken round-robin across (task, kind, fault_type) groups."""
    if limit is None:
        return list(items)
    groups: dict[tuple, list[dict]] = {}
    for it in items:
        groups.setdefault((it["task"], it.get("kind"), it.get("fault_type")), []).append(it)
    picked: list[dict] = []
    queues = list(groups.values())
    while len(picked) < limit and any(queues):
        for queue in queues:
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    chosen = {id(i) for i in picked}
    return [i for i in items if id(i) in chosen]


def load_items(stage: str, tasks: list[str]) -> list[dict]:
    if stage == "calibration":
        rows = [json.loads(line) for line in CALIBRATION_CASES.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return [r for r in rows if r["task"] in tasks]
    from semantic_inputs import gpt2_decoder, load_judge_items, verify_frozen
    decode = gpt2_decoder() if "xsum" in tasks else None
    items: list[dict] = []
    for task in tasks:
        verify_frozen(PILOT_RUNS[task])
        items += load_judge_items(PILOT_RUNS[task], PILOT_INPUT_IDS, decode)
    return items


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--items", choices=("calibration", "pilot"), required=True)
    p.add_argument("--task", choices=("xsum", "wmt14", "both"), required=True)
    p.add_argument("--out", required=True, help="output dir, must start with runs/p14-")
    p.add_argument("--cap-usd", type=float, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="score only N items (round-robin over groups)")
    p.add_argument("--split-questions", action="store_true",
                   help="send each question as its own request (probe only)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    out = Path(args.out)
    if not out.parts or out.name == "" or not out.name.startswith("p14-") or out.parent.name != "runs":
        print(f"refusing --out {args.out}: must be runs/p14-<name>", file=sys.stderr)
        return 2
    if not (args.cap_usd >= 0 and math.isfinite(args.cap_usd)):
        print("--cap-usd must be a finite non-negative number", file=sys.stderr)
        return 2
    tasks = ["xsum", "wmt14"] if args.task == "both" else [args.task]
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
    if args.dry_run:
        return 0

    from typesafe_sdk import TypeSafeClient  # key read by the SDK from the environment
    client = TypeSafeClient()
    status = 0
    try:
        records = score_with_jev(items, client, cache, meter, payload_dir=out / "payloads",
                                 split_questions=args.split_questions)
    except SpendCapReached as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        records, status = exc.records, 3
    name = "records-split.jsonl" if args.split_questions else "records.jsonl"
    tmp = out / (name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    tmp.replace(out / name)
    errors = sum(1 for r in records if r["error"])
    print(f"wrote {len(records)} records ({errors} errors) spent_usd={meter.spent_usd:.6f}")
    return status


if __name__ == "__main__":
    sys.exit(main())
