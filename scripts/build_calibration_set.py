"""Build a deterministic synthetic calibration set (offline, rule-based).

Known-wrong cases copy a development reference and insert one fault.
Known-right cases are the reference itself or a harmless surface variant.
No model writes perturbations and no network is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from metrics import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
FAULT_TYPES = ("number_change", "negation_flip", "entity_swap", "borrowed_sentence", "dropped_clause")
KNOWN_RIGHT_TYPES = ("identity", "surface")
RUNS = {
    "xsum": ROOT / "runs" / "p12-xsum-t0p7-k100-v1",
    "wmt14": ROOT / "runs" / "p12-wmt14-t0p7-k100-v1",
}

NUMBER = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")
NEGATION = re.compile(r"\b(?:cannot|not|never)\b|(?<=\w)n't\b", re.IGNORECASE)
AUXILIARY = re.compile(r"\b(is|are|was|were|has|have|had|will|would|can|could)\b")
PARTICIPLE = re.compile(r"\s+(?:been|\w+(?:ed|en)|made|done|gone|won|got|begun|shown|seen|taken)\b")
CAPITAL_RUN = re.compile(r"[A-Z][\w'\u2019-]*(?:\s+[A-Z][\w'\u2019-]*)*")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
NOT_ENTITY = {"I", "The", "A", "An", "He", "She", "It", "They", "We", "This", "That", "These", "Those", "In", "On", "At"}


def _change_number(token: str, rng: random.Random) -> str:
    integer, dot, fraction = token.partition(".")
    plain = integer.replace(",", "")
    value = int(plain)
    if len(plain) == 4 and 1000 <= value <= 2999 and "," not in integer:
        delta = rng.choice([-1, 1]) * rng.randint(1, 5)
    else:
        delta = rng.randint(1, 9)
    new = value + delta
    if new < 0:
        new = value + abs(delta)
    text = f"{new:,}" if "," in integer else str(new)
    if "," not in integer and len(plain) > 1 and plain.startswith("0"):
        text = str(new).zfill(len(plain))
    return text + dot + fraction


def number_change(row: dict, rows: list[dict], rng: random.Random) -> tuple[str | None, str]:
    matches = list(NUMBER.finditer(row["reference"]))
    if not matches:
        return None, "no number in reference"
    match = rng.choice(matches)
    new = _change_number(match.group(), rng)
    text = row["reference"]
    return text[: match.start()] + new + text[match.end():], ""


def _remove_negation(text: str, match: re.Match) -> str:
    word = match.group().lower()
    start, end = match.start(), match.end()
    if word == "n't":
        before = text[:start]
        if before.lower().endswith("wo"):
            return before[:-2] + ("Wi" if before[-2:] == "Wo" else "wi") + "ll" + text[end:]
        if before.lower().endswith("ca"):
            return before + "n" + text[end:]
        if before.lower().endswith("sha"):
            return None  # type: ignore[return-value]
        return before + text[end:]
    if word == "cannot":
        return text[:start] + ("Can" if match.group()[0].isupper() else "can") + text[end:]
    # "not" / "never": drop the word and one adjoining space.
    head = text[:start].rstrip(" ")
    tail = text[end:].lstrip(" ")
    if not head:
        return tail[:1].upper() + tail[1:]
    if tail[:1] in ".,;:!?" or not tail:
        return head + tail
    return head + " " + tail


def negation_flip(row: dict, rows: list[dict], rng: random.Random) -> tuple[str | None, str]:
    text = row["reference"]
    match = NEGATION.search(text)
    if match:
        before = text[: match.start()].lower().rstrip()
        after = text[match.end():].lower().lstrip()
        if before.endswith(" or") or after.startswith(("only", "just")):
            return None, "negation is part of 'or not' / 'not only'"
        out = _remove_negation(text, match)
        if out and out != text:
            return out, ""
        return None, "negation removal not grammatical"
    for aux in AUXILIARY.finditer(text):
        if aux.group() in {"has", "have", "had"} and not PARTICIPLE.match(text, aux.end()):
            continue
        end = aux.end()
        previous = re.search(r"\b(should|must|may|might|shall)\s+$", text[: aux.start()])
        if previous and aux.group() == "have":
            end = previous.end(1)
        return text[:end] + " not" + text[end:], ""
    return None, "no negation or auxiliary"


MONTHS = {
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
}
POSSESSIVE = re.compile(r"['’]s$")


def _stem(token: str) -> str:
    return re.sub(r"s$", "", token.lower())


EQUIVALENT_ENTITY_GROUPS = (
    {"US", "USA", "U.S.", "United States", "America", "American", "Americans", "States", "US State"},
    {"UK", "U.K.", "Britain", "British", "United Kingdom"},
    {"EU", "European Union", "Europe", "European"},
)
_GROUPS_FOLDED = tuple({e.lower() for e in group} for group in EQUIVALENT_ENTITY_GROUPS)


def _same_group(a: str, b: str) -> bool:
    x, y = a.lower(), b.lower()
    return any(x in group and y in group for group in _GROUPS_FOLDED)


def _near_duplicate(a: str, b: str) -> bool:
    x, y = a.lower(), b.lower()
    if _same_group(a, b):
        return True
    if x in y or y in x:
        return True
    return bool({_stem(t) for t in x.split()} & {_stem(t) for t in y.split()})


def _entities(text: str) -> list[tuple[int, str]]:
    found = []
    first_word = text.split()[0] if text.split() else ""
    for match in CAPITAL_RUN.finditer(text):
        if match.start() == 0:
            continue
        run = POSSESSIVE.sub("", match.group())
        before = text[: match.start()].rstrip()
        if before.endswith((".", "!", "?")) and " " not in run:
            continue
        if run in NOT_ENTITY or run in MONTHS or run == first_word:
            continue
        found.append((match.start(), run))
    return found


def entity_swap(row: dict, rows: list[dict], rng: random.Random) -> tuple[str | None, str]:
    text = row["reference"]
    own = _entities(text)
    if not own:
        return None, "no entity in reference"
    start, run = own[0]
    pool = set()
    for other in rows:
        if other["input_id"] == row["input_id"]:
            continue
        for _, entity in _entities(other["reference"]):
            if (
                entity not in row["source"]
                and entity.lower() not in text.lower()
                and not _near_duplicate(entity, run)
            ):
                pool.add(entity)
    if not pool:
        return None, "no unused entity from other references"
    swap = rng.choice(sorted(pool))
    return text[:start] + swap + text[start + len(run):], ""


def _others(row: dict, rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["input_id"] != row["input_id"]]


def borrowed_sentence(row: dict, rows: list[dict], rng: random.Random) -> tuple[str | None, str]:
    options = []
    for other in _others(row, rows):
        sentence = SENTENCE_END.split(other["reference"].strip())[0]
        if sentence and sentence not in row["reference"]:
            options.append(sentence)
    if not options:
        return None, "no other reference"
    # Join as a clause so the candidate stays one sentence: the case then tests whether
    # a judge catches the unsupported claim, not whether it counts sentences (the XSum
    # task is a one-sentence summary).
    borrowed = rng.choice(options).strip()
    first = borrowed.split(" ", 1)[0]
    # Mid-sentence capitals would mark the splice. Lowercase the first word when it is a
    # function word or the sources or references use it in lowercase (so it is not a name).
    lowercase_words = {w for r in rows for text in (r["source"], r["reference"])
                       for w in re.findall(r"\b[a-z][\w'-]*", text)}
    word = first.rstrip(",;:")
    if word != "I" and (word in NOT_ENTITY or word.lower() in lowercase_words):
        borrowed = borrowed[0].lower() + borrowed[1:]
    if borrowed[-1] not in ".!?":
        borrowed += "."
    base = row["reference"].rstrip()
    if base[-1] in ".!?":
        base = base[:-1]
    return base + ", and " + borrowed, ""


def dropped_clause(row: dict, rows: list[dict], rng: random.Random) -> tuple[str | None, str]:
    text = row["reference"].rstrip()
    commas = list(re.finditer(r",\s", text))
    if not commas:
        return None, "no comma followed by whitespace"
    head, rest = text[: commas[-1].start()], text[commas[-1].end():]
    if len(rest.split()) < 5:
        return None, "remainder under 5 words"
    if len(head.split()) < 5:
        return None, "kept part under 5 words"
    ending = text[-1] if text[-1] in ".!?" else ""
    out = head.rstrip() + ending
    return (out, "") if out != row["reference"] else (None, "no change")


RULES = {
    "number_change": number_change,
    "negation_flip": negation_flip,
    "entity_swap": entity_swap,
    "borrowed_sentence": borrowed_sentence,
    "dropped_clause": dropped_clause,
}


def surface_variant(text: str) -> str:
    out = text.rstrip()
    first = out.split(" ")[0].rstrip(".,;:")
    if first == "I" or (len(first) > 1 and first.isupper()):
        pass  # acronym or "I": keep case, vary only the final punctuation
    elif out[:1].isupper():
        out = out[0].lower() + out[1:]
    elif out[:1].isalpha():
        out = out[0].upper() + out[1:]
    if out.endswith("."):
        out = out[:-1]
    elif out.endswith(("!", "?")):
        out = out[:-1] + "."
    else:
        out += "."
    return out


def make_cases_with_skips(
    task: str, rows: list[dict], seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases: list[dict[str, Any]] = []
    skips: list[dict[str, Any]] = []

    def case(row: dict, kind: str, fault: str, candidate: str) -> dict[str, Any]:
        return {
            "item_id": f"{task}:calib:{row['input_id']}:{kind}:{fault}",
            "task": task,
            "input_id": row["input_id"],
            "kind": kind,
            "fault_type": fault,
            "instructions": row.get("instructions", ""),
            "source": row["source"],
            "reference": row["reference"],
            "candidate": candidate,
            "skip_reason": None,
        }

    for row in rows:
        rng = random.Random(seed + row["input_id"])
        for fault in FAULT_TYPES:
            candidate, reason = RULES[fault](row, rows, rng)
            if candidate is None or candidate == row["reference"]:
                skips.append({"input_id": row["input_id"], "fault_type": fault, "reason": reason or "no change"})
                continue
            cases.append(case(row, "known_wrong", fault, candidate))
        cases.append(case(row, "known_right", "identity", row["reference"]))
        surface = surface_variant(row["reference"])
        if surface != row["reference"]:
            cases.append(case(row, "known_right", "surface", surface))
        else:
            skips.append({"input_id": row["input_id"], "fault_type": "surface", "reason": "no change"})
    return cases, skips


def make_cases(task: str, rows: list[dict], seed: int) -> list[dict[str, Any]]:
    return make_cases_with_skips(task, rows, seed)[0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(task: str, run_dir: Path, decode) -> list[dict[str, Any]]:
    references = {r["input_id"]: r["text"] for r in read_jsonl(run_dir / "references.jsonl")}
    rows = []
    for context in read_jsonl(run_dir / "contexts.jsonl"):
        input_id = context["input_id"]
        if task == "xsum":
            source = decode(context["source_token_ids"])
        else:
            source = context["source_text"]
        rows.append({
            "input_id": input_id,
            "source": source,
            "reference": references[input_id],
            "instructions": context["constraints"],
        })
    return sorted(rows, key=lambda r: r["input_id"])


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve_out(value: str, root: Path = ROOT) -> Path | None:
    """Resolve against the repo root; accept only <root>/runs/p14-*/... (same rule as judge_jev)."""
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        parts = resolved.relative_to((root / "runs").resolve()).parts
    except ValueError:
        return None
    return resolved if parts and parts[0].startswith("p14-") else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="output dir, must start with runs/p14-")
    args = parser.parse_args(argv)
    out = resolve_out(args.out)
    if out is None:
        print(f"refusing --out {args.out}: must resolve to <repo>/runs/p14-<name>[/...]", file=sys.stderr)
        return 2

    from semantic_inputs import gpt2_decoder

    decode = gpt2_decoder()
    out.mkdir(parents=True, exist_ok=True)
    all_cases: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"seed": args.seed, "source_hashes": {}, "counts": {}, "skipped": {}}
    for task, run_dir in RUNS.items():
        rows = load_rows(task, run_dir, decode)
        cases, skips = make_cases_with_skips(task, rows, args.seed)
        all_cases.extend(cases)
        manifest["source_hashes"][task] = {
            name: sha256_file(run_dir / name) for name in ("references.jsonl", "contexts.jsonl")
        }
        counts: dict[str, Any] = {"inputs": len(rows), "total": len(cases)}
        counts["by_kind"] = dict(Counter(c["kind"] for c in cases))
        counts["by_fault_type"] = dict(Counter(f"{c['kind']}:{c['fault_type']}" for c in cases))
        manifest["counts"][task] = counts
        skipped: dict[str, list[dict[str, str]]] = {}
        for skip in skips:
            skipped.setdefault(str(skip["input_id"]), []).append(
                {"fault_type": skip["fault_type"], "reason": skip["reason"]}
            )
        manifest["skipped"][task] = skipped
    cases_path = out / "cases.jsonl"
    temporary = cases_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for case in all_cases:
            file.write(json.dumps(case, ensure_ascii=False) + "\n")
    temporary.replace(cases_path)
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
