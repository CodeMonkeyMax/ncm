"""Second judge (Claude Opus 5.5) through the Message Batches API.

Used for the calibration cases, items Jev is uncertain about, and an audit sample.
Records carry the judge's answers and a decision; failed items carry error and
decision null. Batch ids are persisted before polling so a restart resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from analyze_phase1 import write_json
from judge_cache import JudgeCache, SpendCapReached, SpendMeter, second_cost, spent_from_cache
from judge_jev import BYTES_PER_TOKEN, EstimateExceeded, ROOT, _safe_name, load_items, resolve_out
from semantic_protocol import (
    QUESTION_IDS, SECOND_EFFORT, SECOND_JUDGE_SCHEMA, SECOND_MAX_TOKENS, SECOND_MODEL,
    decide_jev, decide_second, request_hash, second_judge_messages,
)

PROTOCOL_PATH = ROOT / "configs" / "phase1" / "semantic-protocol.json"
DEFAULT_JEV_RECORDS = ROOT / "runs" / "p14-jev-pilot-v1" / "records.jsonl"
AUDIT_SAMPLE = ROOT / "runs" / "p14-audit-v1" / "sample.jsonl"
FRAMING_TOKENS = 500  # fixed per-request allowance for framing
ANSWERS = ("yes", "no", "unsure")
TEXT_FIELDS = ("instructions", "source", "reference", "candidate")


class BatchMismatch(RuntimeError):
    """An unfinished batch does not match the items now to be judged."""


def custom_id_for(item_id: str) -> str:
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:60]


def _system(item: dict[str, Any]) -> str | None:
    return None  # second_judge_messages carries the whole prompt in the user turn


def _params_kwargs(item: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": SECOND_MODEL,
        "max_tokens": SECOND_MAX_TOKENS,
        "messages": second_judge_messages(item),
        "output_config": {"effort": SECOND_EFFORT,
                          "format": {"type": "json_schema", "schema": SECOND_JUDGE_SCHEMA}},
    }
    system = _system(item)
    if system:
        kwargs["system"] = system
    return kwargs


def build_batch_requests(items: list[dict]) -> list:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    seen: dict[str, str] = {}
    requests = []
    for item in items:
        cid = custom_id_for(item["item_id"])
        if cid in seen and seen[cid] != item["item_id"]:
            raise ValueError(f"custom_id collision: {seen[cid]!r} and {item['item_id']!r}")
        if cid in seen:
            raise ValueError(f"duplicate item_id in batch: {item['item_id']!r}")
        seen[cid] = item["item_id"]
        requests.append(Request(custom_id=cid,
                                params=MessageCreateParamsNonStreaming(**_params_kwargs(item))))
    return requests


def _item_input_tokens(item: dict[str, Any]) -> int:
    kwargs = _params_kwargs(item)
    blob = json.dumps({"system": kwargs.get("system"), "messages": kwargs["messages"],
                       "schema": SECOND_JUDGE_SCHEMA}, ensure_ascii=False)
    return math.ceil(len(blob.encode("utf-8")) / BYTES_PER_TOKEN) + FRAMING_TOKENS


def worst_case_cost(items: list[dict]) -> float:
    return sum(second_cost(_item_input_tokens(i), SECOND_MAX_TOKENS) for i in items)


def _base_record(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": item["item_id"], "task": item["task"], "input_id": item.get("input_id"),
        "candidate_rank": item.get("candidate_rank"), "judge": "second",
        "request_hash": request_hash("second", item["task"]),
        "judge_model_resolved": None, "answers": None, "decision": None,
        "input_tokens": None, "output_tokens": None, "cost_usd": 0.0,
        "stop_reason": None, "error": None,
    }


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _valid_answers(data: Any) -> str | None:
    """Return a problem description, or None if data matches the schema keys."""
    if not isinstance(data, dict):
        return "JSON is not an object"
    for qid in QUESTION_IDS:
        entry = data.get(qid)
        if not isinstance(entry, dict):
            return f"missing question {qid}"
        if entry.get("answer") not in ANSWERS:
            return f"{qid}.answer is not one of {ANSWERS}"
        if not isinstance(entry.get("reason"), str):
            return f"{qid}.reason is not a string"
    return None


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def parse_result(result, item: dict[str, Any]) -> dict[str, Any]:
    record = _base_record(item)
    kind = _get(_get(result, "result"), "type")
    if kind != "succeeded":
        record["error"] = f"batch result {kind}"  # not billed
        return record
    message = _get(_get(result, "result"), "message")
    usage = _get(message, "usage")
    inp, out = _get(usage, "input_tokens"), _get(usage, "output_tokens")
    if _is_count(inp) and _is_count(out):
        record.update(input_tokens=inp, output_tokens=out, cost_usd=second_cost(inp, out))
    else:  # billed but usage unreadable: charge the worst case for this item
        record["cost_usd"] = second_cost(_item_input_tokens(item), SECOND_MAX_TOKENS)
        record["usage_unknown"] = True
    record["judge_model_resolved"] = _get(message, "model")
    record["stop_reason"] = _get(message, "stop_reason")
    if record["stop_reason"] in ("refusal", "max_tokens"):
        record["error"] = f"stop_reason {record['stop_reason']}"
        return record
    text = next((_get(b, "text") for b in (_get(message, "content") or [])
                 if _get(b, "type") == "text"), None)
    if not isinstance(text, str):
        record["error"] = "no text block in response"
        return record
    try:
        data = json.loads(text)
    except ValueError as exc:
        record["error"] = f"invalid JSON: {exc}"
        return record
    problem = _valid_answers(data)
    if problem:
        record["error"] = f"schema violation: {problem}"
        return record
    record["answers"] = {qid: data[qid] for qid in QUESTION_IDS}
    record["decision"] = decide_second(record["answers"])
    return record


# ---- batches.jsonl: append-only log of submitted / finished batches ----------

def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _unfinished_batches(path: Path) -> list[dict]:
    if not path.exists():
        return []
    open_batches: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["event"] == "submitted":
            open_batches[row["batch_id"]] = row
        elif row["event"] == "finished":
            open_batches.pop(row["batch_id"], None)
    return list(open_batches.values())


def _wait_for_end(client, batch_id: str, poll_seconds: float, sleep) -> None:
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        sleep(poll_seconds)


def run_second_judge(items: list[dict], client, cache: JudgeCache, meter: SpendMeter,
                     poll_seconds: float = 60, *, out_dir, sleep=time.sleep) -> list[dict]:
    out_dir = Path(out_dir)
    log = out_dir / "batches.jsonl"
    live = [i for i in items if not i.get("skip_reason")]
    hashes = {i["item_id"]: request_hash("second", i["task"]) for i in live}
    todo = [i for i in live if cache.get(i["item_id"], "second", hashes[i["item_id"]]) is None]
    by_id = {i["item_id"]: i for i in todo}
    resumed = _unfinished_batches(log)
    new_records: dict[str, dict] = {}

    if len(resumed) > 1:
        raise BatchMismatch(f"{log} has {len(resumed)} unfinished batches; resolve by hand")
    if resumed:
        batch = resumed[0]
        if not set(by_id) <= set(batch["item_ids"]):
            raise BatchMismatch(
                f"unfinished batch {batch['batch_id']} covers different items than the current "
                f"run ({len(set(by_id) - set(batch['item_ids']))} items not in it); "
                f"refusing to guess. Finish or remove it in {log}.")
        batch_id, mapping = batch["batch_id"], dict(batch["custom_ids"])
    elif todo:
        estimate = worst_case_cost(todo)
        if not meter.can_afford(estimate):
            error = SpendCapReached(
                f"cap ${meter.cap_usd:.4f} would be exceeded: spent ${meter.spent_usd:.6f}, "
                f"worst case for {len(todo)} items ${estimate:.6f}")
            error.records = _collect(live, cache, hashes, new_records)
            raise error
        payloads = out_dir / "payloads"
        payloads.mkdir(parents=True, exist_ok=True)
        for i in todo:
            write_json(payloads / f"{_safe_name(i['item_id'])}.json",
                       {"model": SECOND_MODEL, **_params_kwargs(i)})
        created = client.messages.batches.create(requests=build_batch_requests(todo))
        batch_id = created.id
        mapping = {custom_id_for(i["item_id"]): i["item_id"] for i in todo}
        _append(log, {"event": "submitted", "batch_id": batch_id,
                      "item_ids": [i["item_id"] for i in todo], "custom_ids": mapping})
    else:
        return _collect(live, cache, hashes, new_records)

    _wait_for_end(client, batch_id, poll_seconds, sleep)
    estimate = worst_case_cost(todo)
    actual = 0.0
    unknown: list[str] = []
    for result in client.messages.batches.results(batch_id):
        item_id = mapping.get(result.custom_id)
        if item_id is None:
            unknown.append(result.custom_id)
            continue
        item = by_id.get(item_id)
        if item is None or item_id in new_records:
            continue  # already cached in an earlier partial run, or a duplicate result
        record = parse_result(result, item)
        new_records[item_id] = record
        cache.put(record)
        meter.add(record["cost_usd"])
        actual += record["cost_usd"]
    for item_id, item in by_id.items():
        if item_id not in new_records:  # batch returned nothing for it: error, not billed
            record = _base_record(item)
            record["error"] = "no result returned for item"
            new_records[item_id] = record
            cache.put(record)
    if unknown:
        raise RuntimeError(f"batch {batch_id} returned unknown custom_id(s): {unknown}; "
                           "results for known items were cached, batch left unfinished")
    _append(log, {"event": "finished", "batch_id": batch_id})
    records = _collect(live, cache, hashes, new_records)
    if actual > estimate * (1 + 1e-9) + 1e-12:
        error = EstimateExceeded(
            f"batch {batch_id}: actual cost ${actual:.6f} exceeded the worst-case estimate "
            f"${estimate:.6f}; the cap check is no longer trustworthy, stopping")
        error.records = records
        raise error
    return records


def _collect(live, cache, hashes, new_records) -> list[dict]:
    records = []
    for i in live:
        rec = new_records.get(i["item_id"]) or cache.get(i["item_id"], "second", hashes[i["item_id"]])
        if rec is not None:
            records.append(rec)
    return records


# ---- item groups -------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_uncertain(jev_records: list[dict], high: float, low: float, lookup: dict[str, dict]) -> list[dict]:
    """Items whose Jev decision is uncertain, plus items where Jev errored."""
    picked = []
    for rec in jev_records:
        if rec.get("skip_reason"):
            continue
        if rec.get("error") is not None:
            chosen = True
        elif rec.get("p_task_valid") is None or rec.get("p_material_error") is None:
            continue
        else:
            chosen = decide_jev(rec["p_task_valid"], rec["p_material_error"], high, low) == "uncertain"
        if chosen:
            if rec["item_id"] not in lookup:
                raise ValueError(f"item {rec['item_id']!r} from Jev records not found in the item loader")
            picked.append(lookup[rec["item_id"]])
    return picked


def resolve_rows(rows: list[dict], lookup: dict[str, dict]) -> list[dict]:
    """Audit rows that already hold the text are used as is; others are looked up by item_id."""
    items = []
    for row in rows:
        if all(f in row for f in TEXT_FIELDS) and "task" in row:
            items.append(row)
        elif row["item_id"] in lookup:
            items.append(lookup[row["item_id"]])
        else:
            raise ValueError(f"audit item {row['item_id']!r} not found in the item loader")
    return items


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("calibration", "uncertain", "audit"), required=True)
    p.add_argument("--out", required=True, help="output dir, must start with runs/p14-")
    p.add_argument("--cap-usd", type=float, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--jev-records", default=str(DEFAULT_JEV_RECORDS))
    p.add_argument("--poll-seconds", type=float, default=60)
    return p.parse_args(argv)


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def main(argv=None) -> int:
    args = _parse(argv)
    out = resolve_out(args.out)
    if out is None:
        return _fail(f"refusing --out {args.out}: must resolve to <repo>/runs/p14-<name>[/...]")
    if not (args.cap_usd >= 0 and math.isfinite(args.cap_usd)):
        return _fail("--cap-usd must be a finite non-negative number")
    tasks = ["xsum", "wmt14"]
    if args.group == "calibration":
        items = load_items("calibration", tasks)
    else:
        if args.group == "uncertain":
            jev_path = Path(args.jev_records)
            if not PROTOCOL_PATH.exists():
                return _fail(f"frozen protocol not found: {PROTOCOL_PATH} (run Task 7 first)")
            if not jev_path.exists():
                return _fail(f"Jev records not found: {jev_path}")
            protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        elif not AUDIT_SAMPLE.exists():
            return _fail(f"audit sample not found: {AUDIT_SAMPLE} (run Task 8 first)")
        lookup = {i["item_id"]: i for i in load_items("pilot", tasks)}
        if args.group == "uncertain":
            items = select_uncertain(_read_jsonl(jev_path), protocol["high"], protocol["low"], lookup)
        else:
            items = resolve_rows(_read_jsonl(AUDIT_SAMPLE), lookup)
    items = [i for i in items if not i.get("skip_reason")]
    cache = JudgeCache(out / "cache.jsonl")
    meter = SpendMeter(cap_usd=args.cap_usd, spent_usd=spent_from_cache(cache))
    cached = sum(1 for i in items if cache.get(i["item_id"], "second", request_hash("second", i["task"])))
    todo = [i for i in items if not cache.get(i["item_id"], "second", request_hash("second", i["task"]))]
    print(f"group={args.group} items={len(items)} cached={cached} to_send={len(todo)} "
          f"worst_case_cost_usd={worst_case_cost(todo):.6f} "
          f"spent_so_far_usd={meter.spent_usd:.6f} cap_usd={args.cap_usd}")
    if args.dry_run:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    import anthropic  # key read by the SDK from the environment
    client = anthropic.Anthropic()
    status = 0
    try:
        records = run_second_judge(items, client, cache, meter, args.poll_seconds, out_dir=out)
    except (SpendCapReached, EstimateExceeded) as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        records = exc.records
        status = 3 if isinstance(exc, SpendCapReached) else 4
    tmp = out / "records.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    tmp.replace(out / "records.jsonl")
    errors = sum(1 for r in records if r["error"])
    print(f"wrote {len(records)} records ({errors} errors) spent_usd={meter.spent_usd:.6f}")
    return status


if __name__ == "__main__":
    sys.exit(main())
