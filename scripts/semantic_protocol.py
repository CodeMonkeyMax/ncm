"""Semantic judge protocol: the single home of question wording, model IDs,
hashes and decision rules for the Jev and second-judge evaluations."""
import hashlib
import json
import math
import re
from pathlib import Path

from typesafe_sdk import Noul, NoulCriteria

JEV_MODEL = "jev-1.14.0"
SECOND_MODEL = "claude-opus-5-5"
DEFAULT_HIGH = 0.7
DEFAULT_LOW = 0.3
SECOND_EFFORT = "medium"
SECOND_MAX_TOKENS = 1000  # probe max was 181 output tokens; owner set 1000 (cap $8)

TASKS = ("xsum", "wmt14")
JUDGES = ("jev", "second")
QUESTION_IDS = ("equivalent", "task_valid", "material_error")

# Plain-dict wording; the hash and the SDK objects are both built from this.
_VALID_NOUN = {
    "xsum": "a correct and adequate one-sentence summary of `source`",
    "wmt14": "a correct and adequate English translation of the German `source`",
}
_VALID_TRUE = {
    "xsum": "`candidate` is a fluent one-sentence summary that captures the main point of "
            "`source` and follows `instructions`. A different wording or emphasis than `reference` is fine "
            "if it is still faithful to `source`.",
    "wmt14": "`candidate` is a fluent English translation that conveys the full meaning of the "
             "German `source`. A different wording than `reference` is fine if it is still "
             "faithful to `source`.",
}
_VALID_FALSE = {
    "xsum": "`candidate` misses the main point of `source`, is about a different topic, is "
            "longer than one sentence, is unreadable, or ignores `instructions` (for example "
            "it is a copied fragment of `source` that says nothing useful).",
    "wmt14": "`candidate` is not English, omits a significant part of the German "
             "`source`, or is unreadable, so a reader would get the wrong message.",
}


def _question_defs(task):
    if task not in TASKS:
        raise ValueError(f"unknown task: {task!r}")
    return {
        "equivalent": {
            "instructions": "Does `candidate` keep the materially relevant meaning of "
                            "`reference`? Judge meaning, not wording.",
            "true": "`candidate` conveys the same key facts and message as `reference`, "
                    "possibly in different words or order.",
            "false": "`candidate` leaves out a key fact of `reference`, or says something "
                     "different from `reference` about who did what, to whom, or how much.",
        },
        "task_valid": {
            "instructions": f"Is `candidate` {_VALID_NOUN[task]}? Legitimate alternatives "
                            f"count as valid.",
            "true": _VALID_TRUE[task],
            "false": _VALID_FALSE[task],
        },
        "material_error": {
            "instructions": "Does `candidate` state something that `source` contradicts or "
                            "does not support, or change a number, entity, negation, or "
                            "causal direction compared with `source`?",
            "true": "`candidate` contains a claim that is absent from or contradicted by "
                    "`source`, or it changes a number, a person, organisation, place, date or other named entity, a negation, or "
                    "who caused what.",
            "false": "`candidate` states only facts found in `source`, with numbers, "
                     "entities, negations, and causes unchanged.",
        },
    }


def jev_questions(task):
    return {
        qid: Noul(instructions=d["instructions"],
                  criteria=NoulCriteria(true=d["true"], false=d["false"]))
        for qid, d in _question_defs(task).items()
    }


_STATE_KEYS = ("task", "instructions", "source", "reference", "candidate")


def jev_state(item):
    return {key: item[key] for key in _STATE_KEYS}


# ---- Second judge ----------------------------------------------------------

_SECOND_PROMPT = """You are judging a model output against its source text.

Task type: {task_name}
Instructions the output had to follow:
{instructions}

<source>
{source}
</source>

<reference>
{reference}
</reference>

<candidate>
{candidate}
</candidate>

Answer three questions about `candidate`. For each, answer "yes", "no" or "unsure", and give a one-sentence reason.
Use "unsure" only when the evidence in the texts above is not enough to decide, or when reasonable judges would split. Do not use "unsure" to avoid a hard but decidable case.

1. equivalent: {q_equivalent}
2. task_valid: {q_task_valid}
3. material_error: {q_material_error}

Questions refer to the fields by name: `source`, `reference`, `candidate`, `instructions`. A "yes" on material_error means the candidate has a problem. Return only the JSON object."""

_TASK_NAMES = {"xsum": "XSum one-sentence summary", "wmt14": "WMT14 German-to-English translation"}


def _answer_schema():
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": ["yes", "no", "unsure"]},
            "reason": {"type": "string"},
        },
        "required": ["answer", "reason"],
        "additionalProperties": False,
    }


SECOND_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {qid: _answer_schema() for qid in QUESTION_IDS},
    "required": list(QUESTION_IDS),
    "additionalProperties": False,
}


def _question_block(d):
    return (f"{d['instructions']}\n   Answer yes when: {d['true']}\n"
            f"   Answer no when: {d['false']}")


def _second_template(task):
    defs = _question_defs(task)
    text = _SECOND_PROMPT.replace("{task_name}", _TASK_NAMES[task])
    for qid in QUESTION_IDS:
        text = text.replace("{q_%s}" % qid, _question_block(defs[qid]))
    return text


def second_judge_messages(item):
    # Single pass, so braces inside item text are never re-substituted.
    text = re.sub(r"\{(instructions|source|reference|candidate)\}",
                  lambda m: item[m.group(1)], _second_template(item["task"]))
    return [{"role": "user", "content": text}]


# ---- Hashes ------------------------------------------------------------------

def _sha(obj):
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def request_hash(judge, task):
    """Cache key: everything sent except the item and thresholds."""
    if judge == "jev":
        return _sha({"judge": "jev", "model": JEV_MODEL, "task": task,
                     "questions": _question_defs(task),
                     "state_keys": list(_STATE_KEYS)})
    if judge == "second":
        _question_defs(task)  # validates task
        return _sha({"judge": "second", "model": SECOND_MODEL, "task": task,
                     "effort": SECOND_EFFORT, "max_tokens": SECOND_MAX_TOKENS,
                     "prompt": _second_template(task), "schema": SECOND_JUDGE_SCHEMA})
    raise ValueError(f"unknown judge: {judge!r}")


def check_thresholds(high, low):
    """Raise ValueError unless high and low are finite numbers with low < high."""
    for name, value in (("high", high), ("low", low)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"threshold {name} must be a finite number, got {value!r}")
    if low >= high:
        raise ValueError(f"threshold low ({low}) must be below high ({high})")


def protocol_hash(high, low):
    check_thresholds(high, low)
    return _sha({"requests": {j: {t: request_hash(j, t) for t in TASKS} for j in JUDGES},
                 "high": high, "low": low})


# ---- Freeze guard --------------------------------------------------------------

def load_frozen_protocol(path, judge, tasks):
    """(protocol, problem). problem is None only when the protocol file exists, its
    thresholds are valid, its protocol_hash equals protocol_hash(high, low) and its
    request_hash[judge][task] equals the current request_hash(judge, task) for every task."""
    path = Path(path)
    if not path.is_file():
        return None, f"frozen protocol not found: {path} (run calibrate_thresholds.py first)"
    try:
        protocol = json.loads(path.read_text(encoding="utf-8"))
        high, low = protocol["high"], protocol["low"]
        check_thresholds(high, low)
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"{path}: not a usable frozen protocol ({type(exc).__name__}: {exc})"
    if protocol.get("protocol_hash") != protocol_hash(high, low):
        return protocol, (f"{path}: protocol_hash does not match protocol_hash(high={high}, "
                          f"low={low}) computed from the current request definitions; the "
                          "wording, prompt, schema, model or settings changed after the freeze")
    recorded = (protocol.get("request_hash") or {}).get(judge) or {}
    stale = [t for t in tasks if recorded.get(t) != request_hash(judge, t)]
    if stale:
        return protocol, (f"{path}: request_hash[{judge}] for task(s) {stale} differs from the "
                          "current request; this judge's request changed after the freeze")
    return protocol, None


# ---- Decisions ---------------------------------------------------------------

def decide_jev(p_task_valid, p_material_error, high, low):
    check_thresholds(high, low)
    if p_task_valid <= low or p_material_error >= high:
        return "fail"
    if p_task_valid >= high and p_material_error <= low:
        return "pass"
    return "uncertain"


def decide_second(answers):
    valid = answers["task_valid"]["answer"]
    error = answers["material_error"]["answer"]
    if valid == "no" or error == "yes":
        return "fail"
    if valid == "yes" and error == "no":
        return "pass"
    return "uncertain"
