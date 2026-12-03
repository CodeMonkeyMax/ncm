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
import uuid
import warnings
from pathlib import Path
from typing import Any

from analyze_phase1 import write_json
from judge_cache import (
    JudgeCache, SpendCapReached, SpendMeter, second_cost, spent_from_cache, stage_view, write_records,
)
from judge_jev import (
    BYTES_PER_TOKEN, STAGE_INPUT_IDS, EstimateExceeded, ROOT, _safe_name, load_items, resolve_out,
    select_items,
)
from semantic_protocol import (
    QUESTION_IDS, SECOND_EFFORT, SECOND_JUDGE_SCHEMA, SECOND_MAX_TOKENS, SECOND_MODEL,
    decide_jev, decide_second, load_frozen_protocol, request_hash, second_judge_messages,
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


def _params_kwargs(item: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": SECOND_MODEL,
        "max_tokens": SECOND_MAX_TOKENS,
        "messages": second_judge_messages(item),
        "output_config": {"effort": SECOND_EFFORT,
                          "format": {"type": "json_schema", "schema": SECOND_JUDGE_SCHEMA}},
    }
    # second_judge_messages returns only the user turn (the whole prompt), so no `system`.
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
    if "est_input_tokens" in item:  # stub rebuilt from batches.jsonl (no held-out text)
        return item["est_input_tokens"]
    kwargs = _params_kwargs(item)
    blob = json.dumps({"messages": kwargs["messages"],
                       "schema": SECOND_JUDGE_SCHEMA}, ensure_ascii=False)
    return math.ceil(len(blob.encode("utf-8")) / BYTES_PER_TOKEN) + FRAMING_TOKENS


def worst_case_cost(items: list[dict]) -> float:
    return sum(second_cost(_item_input_tokens(i), SECOND_MAX_TOKENS) for i in items)


def _base_record(item: dict[str, Any], batch_id: str | None = None) -> dict[str, Any]:
    return {
        "item_id": item["item_id"], "task": item["task"], "input_id": item.get("input_id"),
        "candidate_rank": item.get("candidate_rank"), "judge": "second",
        "request_hash": request_hash("second", item["task"]),
        "judge_model_resolved": None, "answers": None, "decision": None,
        "input_tokens": None, "output_tokens": None, "cost_usd": 0.0,
        "stop_reason": None, "error": None, "batch_id": batch_id,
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


def parse_result(result, item: dict[str, Any], batch_id: str | None = None) -> dict[str, Any]:
    """`item` needs item_id and task; input_id, candidate_rank and est_input_tokens are optional.
    The text fields are not needed unless usage is unknown and est_input_tokens is absent."""
    record = _base_record(item, batch_id)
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


# ---- batches.jsonl: append-only log of intent / submitted / finished rows ----
# intent: written BEFORE create (item ids, custom_id -> entry with request_hash); submitted: after.
# An entry holds item_id, task, input_id, candidate_rank, request_hash, est_input_tokens
# and never any held-out text.

class UnknownResult(RuntimeError):
    """A batch returned a custom_id that is not in the stored mapping."""


class IntentWithoutBatch(RuntimeError):
    """An intent row has no batch id: a billed batch may exist."""


def _repair_tail(path: Path) -> None:
    """If the last line is unterminated: keep it (add newline) when valid JSON, else drop it."""
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    tail = data.rsplit(b"\n", 1)[-1]
    try:
        json.loads(tail.decode("utf-8"))
        with open(path, "ab") as f:
            f.write(b"\n")
    except ValueError:
        with open(path, "r+b") as f:
            f.truncate(len(data) - len(tail))


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    terminated = lines[-1] == b""
    if terminated:
        lines.pop()
    rows = []
    for number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw.decode("utf-8")))
        except ValueError as exc:
            if number == len(lines) and not terminated:
                warnings.warn(f"{path}: ignoring partial last line {number} ({exc})", stacklevel=3)
                break
            raise ValueError(f"{path}: malformed row at line {number}: {exc}") from exc
    return rows


def _unfinished_batches(path: Path) -> list[dict]:
    """Submitted batches without a finished row. Raises IntentWithoutBatch on a dangling intent."""
    open_batches: dict[str, dict] = {}
    intents: dict[str, dict] = {}
    for row in _read_log(path):
        if row["event"] == "intent":
            intents[row["intent_id"]] = row
        elif row["event"] == "submitted":
            intents.pop(row.get("intent_id"), None)
            open_batches[row["batch_id"]] = row
        elif row["event"] == "finished":
            open_batches.pop(row["batch_id"], None)
    if intents:
        raise IntentWithoutBatch(
            f"{path} has {len(intents)} intent row(s) with no batch id: a request to create a batch "
            "may have reached Anthropic and been billed. Check the Anthropic console (or list "
            "batches) for a batch created at that time, then fix batches.jsonl by hand.")
    return list(open_batches.values())


def _wait_for_end(client, batch_id: str, poll_seconds: float, sleep) -> None:
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        sleep(poll_seconds)


def _entry(item: dict[str, Any]) -> dict[str, Any]:
    return {"item_id": item["item_id"], "task": item["task"], "input_id": item.get("input_id"),
            "candidate_rank": item.get("candidate_rank"),
            "request_hash": request_hash("second", item["task"]),
            "est_input_tokens": _item_input_tokens(item)}


def _cached_for_batch(cache: JudgeCache, entry: dict, batch_id: str):
    """Cached record (success or error) for this item that came from this batch, else None."""
    key = (entry["item_id"], "second", entry["request_hash"])
    rec = cache.get(*key)
    if rec is not None and rec.get("batch_id") == batch_id:
        return rec
    for rec in cache.errors():
        if (rec["item_id"], rec["judge"], rec["request_hash"]) == key and rec.get("batch_id") == batch_id:
            return rec
    return None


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
        batch_id, mapping = batch["batch_id"], dict(batch["custom_ids"])
        in_batch = {e["item_id"] for e in mapping.values()}
        if not set(by_id) <= in_batch:
            raise BatchMismatch(
                f"unfinished batch {batch_id} does not cover {len(set(by_id) - in_batch)} of the "
                f"items now to be judged; refusing to guess. Finish or remove it in {log}.")
        for i in live:
            entry = mapping.get(custom_id_for(i["item_id"]))
            if entry is not None and entry["request_hash"] != hashes[i["item_id"]]:
                raise BatchMismatch(
                    f"unfinished batch {batch_id}: item {i['item_id']!r} was submitted with a different "
                    "request (request_hash changed: prompt, schema, model or settings). Refusing to "
                    "resume; results would not match the current protocol.")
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
        mapping = {custom_id_for(i["item_id"]): _entry(i) for i in todo}
        requests = build_batch_requests(todo)
        intent_id = uuid.uuid4().hex
        _append(log, {"event": "intent", "intent_id": intent_id,
                      "item_ids": [i["item_id"] for i in todo], "custom_ids": mapping})
        batch_id = client.messages.batches.create(requests=requests).id
        _append(log, {"event": "submitted", "intent_id": intent_id, "batch_id": batch_id,
                      "item_ids": [i["item_id"] for i in todo], "custom_ids": mapping})
    else:
        return _collect(live, cache, hashes, new_records)

    _wait_for_end(client, batch_id, poll_seconds, sleep)
    estimate = 0.0
    actual = 0.0
    seen: set[str] = set()
    unknown: list[str] = []

    def stub(entry):
        return {k: entry[k] for k in ("item_id", "task", "input_id", "candidate_rank")} | {
            "est_input_tokens": entry["est_input_tokens"]}

    def store(entry, record):
        nonlocal estimate, actual
        record["request_hash"] = entry["request_hash"]
        new_records[entry["item_id"]] = record
        cache.put(record)
        meter.add(record["cost_usd"])
        estimate += second_cost(entry["est_input_tokens"], SECOND_MAX_TOKENS)
        actual += record["cost_usd"]

    for result in client.messages.batches.results(batch_id):
        entry = mapping.get(result.custom_id)
        if entry is None:
            unknown.append(result.custom_id)
            continue
        if result.custom_id in seen:
            continue  # duplicate result
        seen.add(result.custom_id)
        existing = _cached_for_batch(cache, entry, batch_id)
        if existing is not None:  # already cached (and metered) by an earlier partial run
            new_records[entry["item_id"]] = existing
            continue
        store(entry, parse_result(result, stub(entry), batch_id))
    for cid, entry in mapping.items():
        if cid in seen:
            continue
        existing = _cached_for_batch(cache, entry, batch_id)
        if existing is not None:
            new_records[entry["item_id"]] = existing
            continue
        record = _base_record(stub(entry), batch_id)  # batch returned nothing: error, not billed
        record["error"] = "no result returned for item"
        store(entry, record)
    records = _collect(live, cache, hashes, new_records)
    exceeded = actual > estimate * (1 + 1e-9) + 1e-12
    if exceeded:
        error = EstimateExceeded(
            f"batch {batch_id}: actual cost ${actual:.6f} exceeded the worst-case estimate "
            f"${estimate:.6f}; the cap check is no longer trustworthy, stopping")
    elif unknown:
        error = UnknownResult(
            f"batch {batch_id} returned unknown custom_id(s): {unknown}; results for known items "
            "were cached, batch left unfinished")
    else:
        error = None
    if not unknown:
        _append(log, {"event": "finished", "batch_id": batch_id})
    if error is not None:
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


def before_first_pass(items: list[dict], jev_records: list[dict], high: float, low: float) -> list[dict]:
    """Keep uncertain items ranked before the first confident Jev pass of their pool.

    Pass-within-K counts a pool once any of its first K candidates passes. Once Jev passes rank r,
    the pool passes for every K > r whatever later items say, and items after r are outside any
    K <= r. So resolving only earlier items leaves every judge-resolved curve unchanged."""
    first: dict[tuple, int] = {}
    for rec in jev_records:
        if rec.get("error") is not None or rec.get("skip_reason"):
            continue
        if rec.get("p_task_valid") is None or rec.get("p_material_error") is None:
            continue
        if decide_jev(rec["p_task_valid"], rec["p_material_error"], high, low) == "pass":
            key = (rec["item_id"].split(":", 1)[0], rec["input_id"])
            first[key] = min(first.get(key, rec["candidate_rank"]), rec["candidate_rank"])
    return [i for i in items
            if i["candidate_rank"] < first.get((i["task"], i["input_id"]), float("inf"))]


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


def make_client():
    """The live Anthropic client; the SDK reads the key from the environment. Tests replace this."""
    import anthropic
    return anthropic.Anthropic()


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("calibration", "uncertain", "audit"), required=True)
    p.add_argument("--out", required=True, help="output dir, must start with runs/p14-")
    p.add_argument("--cap-usd", type=float, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--jev-records", default=str(DEFAULT_JEV_RECORDS))
    p.add_argument("--stage", choices=tuple(STAGE_INPUT_IDS), default="pilot",
                   help="held-out item set for the uncertain and audit groups (default pilot)")
    p.add_argument("--task", choices=("xsum", "wmt14", "both"), default="both",
                   help="tasks for the uncertain and audit groups (default both)")
    p.add_argument("--audit-sample", default=str(AUDIT_SAMPLE))
    p.add_argument("--before-first-pass", action="store_true",
                   help="uncertain group: only items ranked before their pool's first Jev pass "
                        "(pass-within-K curves are unchanged)")
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--limit", type=int, default=None,
                   help="probe: judge only N items (round-robin over task, then kind/fault)")
    p.add_argument("--protocol", default=None,
                   help="frozen protocol (default configs/phase1/semantic-protocol.json)")
    return p.parse_args(argv)


def _item_line(item: dict, record: dict | None) -> str:
    """One probe line: ids and the response size, never any text."""
    if record is None:
        tail = "output_tokens=- stop_reason=- (not sent)"
    else:
        tail = (f"output_tokens={record.get('output_tokens')} "
                f"stop_reason={record.get('stop_reason')} error={record.get('error')}")
    return (f"  item {item['item_id']} task={item['task']} kind={item.get('kind', '-')} "
            f"fault={item.get('fault_type', '-')} {tail}")


def _print_probe(items: list[dict], lookup) -> None:
    records = [lookup(i) for i in items]
    for item, record in zip(items, records):
        print(_item_line(item, record))
    seen = [r["output_tokens"] for r in records if r and _is_count(r.get("output_tokens"))]
    print(f"probe: max_output_tokens={max(seen) if seen else '-'} over {len(seen)} answered item(s); "
          f"SECOND_MAX_TOKENS={SECOND_MAX_TOKENS}")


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
    if args.limit is not None and args.limit < 1:
        return _fail("--limit must be a positive integer")
    protocol_path = _resolve_protocol(args.protocol)
    tasks = ["xsum", "wmt14"]
    if args.group == "calibration":
        items = load_items("calibration", tasks)
    else:
        tasks = ["xsum", "wmt14"] if args.task == "both" else [args.task]
        # Held-out scoring is gated by the freeze; a dry run only warns.
        protocol, problem = load_frozen_protocol(protocol_path, "second", tasks)
        if problem and not args.dry_run:
            return _fail(f"refusing to judge held-out items: {problem}")
        if problem:
            print(f"WARNING: the freeze guard would refuse a real run: {problem}", file=sys.stderr)
        if args.group == "uncertain":
            jev_path = Path(args.jev_records)
            if protocol is None:
                return _fail(f"no usable frozen protocol at {protocol_path} (run Task 7 first); "
                             "the uncertain group needs its thresholds")
            if not jev_path.exists():
                return _fail(f"Jev records not found: {jev_path}")
        elif not Path(args.audit_sample).exists():
            return _fail(f"audit sample not found: {args.audit_sample} (run Task 8 first)")
        lookup = {i["item_id"]: i for i in load_items(args.stage, tasks)}
        if args.group == "uncertain":
            jev_rows = _read_jsonl(jev_path)
            jev_rows = [r for r in jev_rows if r["item_id"].split(":", 1)[0] in tasks]
            items = select_uncertain(jev_rows, protocol["high"], protocol["low"], lookup)
            if args.before_first_pass:
                items = before_first_pass(items, jev_rows, protocol["high"], protocol["low"])
        else:
            items = resolve_rows(_read_jsonl(Path(args.audit_sample)), lookup)
    stage_items = [i for i in items if not i.get("skip_reason")]  # the stage's full item set
    items = select_items(stage_items, args.limit)
    cache = JudgeCache(out / "cache.jsonl")
    meter = SpendMeter(cap_usd=args.cap_usd, spent_usd=spent_from_cache(cache))

    def latest(i):
        return cache.latest(i["item_id"], "second", request_hash("second", i["task"]))

    cached = sum(1 for i in items if cache.get(i["item_id"], "second", request_hash("second", i["task"])))
    todo = [i for i in items if not cache.get(i["item_id"], "second", request_hash("second", i["task"]))]
    print(f"group={args.group} items={len(items)} cached={cached} to_send={len(todo)} "
          f"worst_case_cost_usd={worst_case_cost(todo):.6f} "
          f"spent_so_far_usd={meter.spent_usd:.6f} cap_usd={args.cap_usd}")
    if args.limit is not None:
        _print_probe(items, latest)
    if args.dry_run:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    client = make_client()
    status = 0
    try:
        records = run_second_judge(items, client, cache, meter, args.poll_seconds, out_dir=out)
    except (SpendCapReached, EstimateExceeded, UnknownResult) as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        records = exc.records
        status = {SpendCapReached: 3, EstimateExceeded: 4}.get(type(exc), 5)
    except BaseException:
        try:  # keep the stage view in step with what was billed, without masking the error
            _write_stage(out, cache, stage_items)
        except Exception as rebuild_error:
            print(f"WARNING: stage records not rebuilt: {rebuild_error!r}", file=sys.stderr)
        raise
    print(f"this run: {len(records)} records ({sum(1 for r in records if r['error'])} errors)")
    _write_stage(out, cache, stage_items)
    print(f"spent_usd={meter.spent_usd:.6f}")
    if args.limit is not None:
        _print_probe(items, latest)
    return status


def _write_stage(out: Path, cache: JudgeCache, stage_items: list[dict]) -> None:
    """records.jsonl covers the group's full item set (no --limit), rebuilt from the cache."""
    stage = stage_view(cache, stage_items, "second", lambda i: request_hash("second", i["task"]))
    write_records(out / "records.jsonl", stage)
    errors = sum(1 for r in stage if r["error"])
    print(f"wrote {len(stage)} stage records ({errors} errors) to {out / 'records.jsonl'}")


def _resolve_protocol(value: str | None) -> Path:
    if value is None:
        return PROTOCOL_PATH  # read at call time so tests can point it elsewhere
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    sys.exit(main())
