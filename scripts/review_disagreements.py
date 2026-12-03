"""Blind owner review of judge disagreements.

Shows only task, input id, source, reference and candidate, in queue order. Never loads or
prints judge outputs. Answers are appended to a JSONL log (one write + flush per answer);
a restart skips item_ids that already have a verdict. Local only.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

from judge_jev import resolve_out

VERDICTS = {"c": "correct", "e": "error", "?": "cannot_tell"}
PROMPT = "[c] correct  [e] has an error  [?] can't tell  [n] note  [q] quit > "


def _load_done(path: Path) -> tuple[set[str], str]:
    """Reviewed item_ids, plus a prefix for the next write. Drops a partial last line."""
    done: set[str] = set()
    if not path.exists():
        return done, ""
    raw = path.read_bytes()
    terminated = raw.endswith(b"\n") or not raw
    lines = raw.split(b"\n")
    if terminated:
        lines = lines[:-1]
    truncate_to = None
    offset = 0
    for number, line in enumerate(lines, 1):
        is_last = number == len(lines)
        if line.strip():
            try:
                done.add(json.loads(line.decode("utf-8"))["item_id"])
            except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                if is_last and not terminated:
                    warnings.warn(f"{path}: ignoring partial last line {number} ({exc})", stacklevel=2)
                    truncate_to = offset
                    break
                raise ValueError(f"{path}: malformed record at line {number}: {exc}") from exc
        offset += len(line) + 1
    if truncate_to is not None:
        with open(path, "r+b") as f:
            f.truncate(truncate_to)
        return done, ""
    return done, ("" if terminated else "\n")


def _show(print_fn, position: int, total: int, item: dict) -> None:
    print_fn("")
    print_fn(f"=== Item {position} of {total} ===")
    print_fn(f"Task: {item['task']}")
    print_fn(f"Input: {item['input_id']}")
    print_fn(f"Source:\n{item['source']}")
    print_fn(f"Reference:\n{item['reference']}")
    print_fn(f"Candidate:\n{item['candidate']}")


def run(queue: list[str], items_by_id: dict, out_path: Path, input_fn=input, print_fn=print) -> int:
    """Review items in queue order. Returns the number of verdicts written this session."""
    missing = [i for i in queue if i not in items_by_id]
    if missing:
        raise ValueError(f"queue item_ids not found in the item loader: {missing[:3]}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done, prefix = _load_done(out_path)
    written = 0
    for position, item_id in enumerate(queue, 1):
        if item_id in done:
            continue
        _show(print_fn, position, len(queue), items_by_id[item_id])
        notes: list[str] = []
        while True:
            try:
                answer = input_fn(PROMPT).strip().lower()
            except EOFError:
                return written
            if answer == "q":
                return written
            if answer == "n":
                try:
                    notes.append(input_fn("Note: ").strip())
                except EOFError:
                    return written
                continue
            if answer not in VERDICTS:
                print_fn("Please answer c, e, ?, n or q.")
                continue
            record = {"item_id": item_id, "verdict": VERDICTS[answer],
                      "note": " | ".join(n for n in notes if n),
                      "reviewed_utc": datetime.now(timezone.utc).isoformat()}
            with open(out_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(prefix + json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            prefix = ""
            done.add(item_id)
            written += 1
            break
    print_fn("All items reviewed.")
    return written


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue", required=True, help="queue.json written by audit_sample.py --queue")
    p.add_argument("--out", required=True, help="verdicts.jsonl, must resolve under runs/p14-*")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    out = resolve_out(args.out)
    if out is None:
        print(f"refusing --out {args.out}: must resolve to <repo>/runs/p14-<name>/...", file=sys.stderr)
        return 2
    queue_path = Path(args.queue)
    if not queue_path.exists():
        print(f"queue not found: {queue_path}", file=sys.stderr)
        return 2
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    if isinstance(queue, dict):
        queue = queue["item_ids"]
    from judge_jev import load_items
    items = {i["item_id"]: i for i in load_items("pilot", ["xsum", "wmt14"])}
    run(queue, items, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
