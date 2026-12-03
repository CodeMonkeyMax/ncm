"""Append-only judge cache and spend meter.

Cache records are JSON lines with at least item_id, judge, request_hash,
error (None on success, a string on failure) and cost_usd. A record is a
success iff error is None. Other fields pass through untouched.
"""
import json
import math
import warnings
from pathlib import Path

JEV_INPUT_USD_PER_M = 0.042
SECOND_INPUT_USD_PER_M = 2.00
SECOND_OUTPUT_USD_PER_M = 10.00

# Tolerance for float equality in can_afford: spending exactly up to the cap
# (e.g. 0.1 + 0.2 + 0.7 vs cap 1.0) must not be refused due to rounding.
_EPSILON = 1e-9


class SpendCapReached(RuntimeError):
    pass


def jev_cost(input_tokens: int) -> float:
    return input_tokens * JEV_INPUT_USD_PER_M / 1e6


def second_cost(input_tokens: int, output_tokens: int) -> float:
    return input_tokens * SECOND_INPUT_USD_PER_M / 1e6 + output_tokens * SECOND_OUTPUT_USD_PER_M / 1e6


def _key(record):
    return (record["item_id"], record["judge"], record["request_hash"])


class JudgeCache:
    def __init__(self, path):
        self.path = Path(path)
        self._success = {}
        self._latest = {}
        self._total_cost = 0.0
        self._truncate_to = None  # byte offset of a partial tail line, if any
        self._needs_newline = False  # valid last record lacks its terminating newline
        if self.path.exists():
            self._load()

    def _load(self):
        data = self.path.read_bytes()
        lines = data.split(b"\n")
        terminated = True
        if lines and lines[-1] == b"":
            lines.pop()
        else:
            terminated = False  # the last line has no trailing newline
        offset = 0
        for number, raw in enumerate(lines, start=1):
            line_len = len(raw) + 1
            is_last = number == len(lines)
            if raw.strip():
                try:
                    record = json.loads(raw.decode("utf-8"))
                    if not isinstance(record, dict):
                        raise ValueError("not an object")
                    key = _key(record)
                except (ValueError, KeyError, UnicodeDecodeError) as exc:
                    if is_last and not terminated:
                        warnings.warn(
                            f"{self.path}: ignoring partial last line {number} ({exc})",
                            stacklevel=3,
                        )
                        self._truncate_to = offset
                        break
                    raise ValueError(f"{self.path}: malformed record at line {number}: {exc}") from exc
                self._index(record, key)
            offset += line_len
        if lines and not terminated and self._truncate_to is None:
            self._needs_newline = True

    def _index(self, record, key):
        self._latest[key] = record
        if record.get("error") is None:
            self._success[key] = record
        self._total_cost += record.get("cost_usd") or 0.0

    def get(self, item_id, judge, request_hash):
        return self._success.get((item_id, judge, request_hash))

    def latest(self, item_id, judge, request_hash):
        """The latest success for this key, else the latest error, else None."""
        key = (item_id, judge, request_hash)
        return self._success.get(key) or self._latest.get(key)

    def keys(self):
        """(item_id, judge, request_hash) of every key seen, in first-seen order."""
        return list(self._latest)

    def put(self, record):
        key = _key(record)
        cost = record.get("cost_usd")
        if cost is not None and (
            isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost)
        ):
            raise ValueError(f"cost_usd must be a finite number or None, got {cost!r}")
        line = json.dumps(record, ensure_ascii=False) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._truncate_to is not None:
            # Drop the crash fragment so the new record starts on its own line.
            with open(self.path, "r+b") as f:
                f.truncate(self._truncate_to)
            self._truncate_to = None
        elif self._needs_newline:
            line = "\n" + line
            self._needs_newline = False
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
        self._index(record, key)

    def errors(self):
        return [
            rec for key, rec in self._latest.items()
            if rec.get("error") is not None and key not in self._success
        ]

    @property
    def total_cost(self):
        return self._total_cost


def stage_view(cache: JudgeCache, items, judge: str, hash_for, skip_record=None) -> list[dict]:
    """The stage's records.jsonl rows: one per item of the stage's full item set, in item order.

    Per item: the latest success under the current request hash (hash_for(item)), else the
    latest error under it. If there is none, the latest record under another request hash
    (success first), so that downstream request-hash checks see and refuse it rather than
    treating the item as merely missing. Items with a skip_reason get skip_record(item) when
    given. Items the cache has never seen are left out. A pure function of (items, cache)."""
    others: dict[str, list[dict]] = {}
    for item_id, j, rhash in cache.keys():
        if j == judge:
            others.setdefault(item_id, []).append(cache.latest(item_id, j, rhash))
    rows = []
    for item in items:
        if item.get("skip_reason") and skip_record is not None:
            rows.append(skip_record(item))
            continue
        current = hash_for(item)
        record = cache.latest(item["item_id"], judge, current)
        if record is None:
            alt = [r for r in others.get(item["item_id"], []) if r["request_hash"] != current]
            ok = [r for r in alt if r.get("error") is None]
            record = (ok or alt or [None])[-1]
        if record is not None:
            rows.append(record)
    return rows


def write_records(path, records) -> None:
    """Atomically replace a records.jsonl view."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    tmp.replace(path)


def spent_from_cache(cache: JudgeCache) -> float:
    """Sum cost_usd over all records, errors included (they can be billed)."""
    return cache.total_cost


def _check_amount(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value) or value < 0:
        raise ValueError(f"amount must be a non-negative number, got {value!r}")


class SpendMeter:
    """Tracks spend against an owner-approved cap.

    Callers must pass a worst-case estimate to can_afford before each call and
    add the actual cost afterwards; the meter cannot stop a call it was not asked about.
    """

    def __init__(self, cap_usd: float, spent_usd: float = 0.0):
        self.cap_usd = cap_usd
        self.spent_usd = spent_usd

    def can_afford(self, estimate_usd: float) -> bool:
        _check_amount(estimate_usd)
        return self.spent_usd + estimate_usd <= self.cap_usd + _EPSILON

    def add(self, actual_usd: float) -> None:
        _check_amount(actual_usd)
        self.spent_usd += actual_usd

    @property
    def remaining(self) -> float:
        return self.cap_usd - self.spent_usd
