"""XSum judges versus human faithfulness labels (P1.4b).

Design: docs/superpowers/specs/2026-12-03-xsum-human-labels-design.md.

Subcommands (all outputs under runs/p14-xsum-human-v1 unless --out is given):
  build   build judge items from the Maynez et al. (2020) hallucination annotations
  jev     score every item with Jev (frozen protocol wording, request_hash unchanged)
  sample  draw the stratified second-judge sample (seed 20261203)
  second  score the sample with the second judge (Message Batches)
  analyze compare judge decisions with the human labels

The judges see exactly what the NCM model reads: the first 512 GPT-2 tokens of the
article. The reference summary appended to each stored passage starts at token 512 and is
never part of `source`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

ANNOTATIONS = ROOT / ".local" / "artifacts" / "xsum-factuality"
HALLUCINATION_CSV = ANNOTATIONS / "hallucination_annotations_xsum_summaries.csv"
POSITION_MAP = ANNOTATIONS / "test-position-map.json"
DATASET = ROOT / ".local" / "artifacts" / "datasets" / "xsum"
DEFAULT_OUT = ROOT / "runs" / "p14-xsum-human-v1"
PREFIX_LEN = 512
HELD_OUT = range(200)  # Phase 1 evaluation inputs: never used here
SYSTEMS = ("Gold", "BERTS2S", "PtGen", "TConvS2S", "TranS2S")
INSTRUCTIONS = "summarize the source article"
SAMPLE_SEED = 20261203
SAMPLE_PER_LABEL = 140


# ---- labels and items -----------------------------------------------------------------

def unescape(text: str) -> str:
    """The annotation CSV escapes apostrophes as \\'."""
    return text.replace("\\'", "'").replace('\\"', '"')


def human_labels(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Per (bbcid, system): workers, how many marked no hallucinated span (NULL), the summary.

    A worker can have several span rows; the worker counts as 'clean' only if every row is NULL."""
    spans: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    text: dict[tuple[str, str], str] = {}
    for r in rows:
        key = (r["bbcid"], r["system"])
        spans[key][r["worker_id"]].append(r["hallucination_type"])
        text.setdefault(key, r["summary"])
    out = {}
    for key, workers in spans.items():
        clean = sum(1 for types in workers.values() if all(t == "NULL" for t in types))
        n = len(workers)
        out[key] = {"workers": n, "clean_workers": clean, "summary": unescape(text[key]),
                    "faithful_majority": clean * 2 > n,
                    "faithful_unanimous": clean == n}
    return out


def build_items(rows, position_map, passages, references, decode) -> tuple[list[dict], dict]:
    labels = human_labels(rows)
    items, excluded = [], []
    for (bbcid, system), lab in sorted(labels.items()):
        positions = position_map[bbcid]["positions"]
        if any(p in HELD_OUT for p in positions):
            excluded.append(bbcid)
            continue
        if len(positions) != 1:
            raise ValueError(f"bbcid {bbcid}: expected one test position, got {positions}")
        pos = positions[0]
        tokens = list(passages[pos])
        if len(tokens) <= PREFIX_LEN:
            raise ValueError(f"position {pos}: passage has no tokens after the {PREFIX_LEN}-token prefix")
        items.append({
            "item_id": f"xsum-human:{bbcid}:{system}",
            "task": "xsum", "bbcid": bbcid, "system": system, "test_position": pos,
            "input_id": pos, "candidate_rank": SYSTEMS.index(system),
            "instructions": INSTRUCTIONS,
            "source": decode([t for t in tokens[:PREFIX_LEN] if t != PAD]),
            "reference": references[pos],
            "candidate": lab["summary"],
            "workers": lab["workers"], "clean_workers": lab["clean_workers"],
            "faithful_majority": lab["faithful_majority"],
            "faithful_unanimous": lab["faithful_unanimous"],
            "skip_reason": None, "dedupe_key": None,
        })
    report = {"items": len(items), "excluded_bbcids_in_inputs_0_199": sorted(set(excluded)),
              "by_system_label": Counter(f"{i['system']}:{'faithful' if i['faithful_majority'] else 'hallucinated'}"
                                         for i in items),
              "workers_per_summary": Counter(i["workers"] for i in items)}
    return items, report


PAD = 50257  # padding id used in the stored passages (outside GPT-2's vocabulary)


def _alnum(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def check_prefix_clean(items: list[dict], passages, references, decode) -> list[int]:
    """The reference must open the tokens after the prefix and must not occur in the prefix.

    Compared as lowercase alphanumerics on the first 40 characters, because at the boundary the
    stored tokens can merge with the article's last word. Returns the failing positions."""
    bad = []
    for pos in sorted({it["test_position"] for it in items}):
        head = _alnum(references[pos])[:40]
        tokens = list(passages[pos])
        prefix = _alnum(decode([t for t in tokens[:PREFIX_LEN] if t != PAD]))
        tail = _alnum(decode([t for t in tokens[PREFIX_LEN:] if t != PAD]))
        if not tail.startswith(head) or head in prefix:
            bad.append(pos)
    return bad


def casing_items(items: list[dict]) -> list[dict]:
    """Side check: Gold rows with the dataset's cased reference as the candidate."""
    out = []
    for it in items:
        if it["system"] == "Gold":
            out.append(dict(it, item_id=it["item_id"] + ":cased", candidate=it["reference"],
                            system="Gold-cased"))
    return out


def stratified_sample(items: list[dict], per_label: int = SAMPLE_PER_LABEL,
                      seed: int = SAMPLE_SEED) -> list[dict]:
    """Up to per_label faithful and per_label hallucinated items, spread evenly over systems."""
    rng = random.Random(seed)
    picked = []
    for faithful in (True, False):
        pools = {s: [i for i in items if i["system"] == s and i["faithful_majority"] == faithful]
                 for s in SYSTEMS}
        for pool in pools.values():
            rng.shuffle(pool)
        chosen, idx = [], 0
        while len(chosen) < per_label and any(idx < len(p) for p in pools.values()):
            for s in SYSTEMS:
                if idx < len(pools[s]) and len(chosen) < per_label:
                    chosen.append(pools[s][idx])
            idx += 1
        picked += chosen
    return picked


# ---- analysis -------------------------------------------------------------------------

def three_way(p: float | None, high: float, low: float) -> str:
    """material_error probability -> 'clean' (<= low), 'error' (>= high) or 'uncertain'."""
    if p is None:
        return "missing"
    if p <= low:
        return "clean"
    if p >= high:
        return "error"
    return "uncertain"


def second_material(answers: dict | None) -> str:
    if not answers:
        return "missing"
    a = (answers.get("material_error") or {}).get("answer")
    return {"no": "clean", "yes": "error", "unsure": "uncertain"}.get(a, "missing")


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def auc(scores_pos: list[float], scores_neg: list[float]) -> float | None:
    """P(score of a hallucinated item > score of a faithful item); ties count half."""
    if not scores_pos or not scores_neg:
        return None
    wins = 0.0
    for p in scores_pos:
        for q in scores_neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(scores_pos) * len(scores_neg))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def confusion(items: list[dict], decision_of, label_key: str) -> dict:
    """Counts of judge decision by human label, plus the two pre-registered error rates."""
    table = {"faithful": Counter(), "hallucinated": Counter()}
    for it in items:
        table["faithful" if it[label_key] else "hallucinated"][decision_of(it)] += 1
    f, h = table["faithful"], table["hallucinated"]
    nf, nh = sum(f.values()), sum(h.values())
    pairs = [(d == "error", not it[label_key]) for it in items
             for d in [decision_of(it)] if d in ("clean", "error")]
    return {
        "faithful": dict(f), "hallucinated": dict(h),
        "false_fail_rate": f["error"] / nf if nf else None,
        "false_fail_ci95": wilson(f["error"], nf),
        "false_pass_rate": h["clean"] / nh if nh else None,
        "false_pass_ci95": wilson(h["clean"], nh),
        "uncertain_share": (f["uncertain"] + h["uncertain"]) / (nf + nh) if nf + nh else None,
        "kappa_confident": cohen_kappa(pairs), "n_confident": len(pairs),
    }


def analyze(items, jev_by_id, second_by_id, high, low, sample_ids) -> dict:
    def jev_me(it):
        r = jev_by_id.get(it["item_id"])
        return three_way(r and r.get("p_material_error"), high, low) if r and not r.get("error") else "missing"

    def jev_pass(it):
        r = jev_by_id.get(it["item_id"])
        if not r or r.get("error") or r.get("p_task_valid") is None:
            return "missing"
        from semantic_protocol import decide_jev
        d = decide_jev(r["p_task_valid"], r["p_material_error"], high, low)
        return {"pass": "clean", "fail": "error"}.get(d, "uncertain")

    def sec_me(it):
        r = second_by_id.get(it["item_id"])
        return second_material(r.get("answers")) if r and not r.get("error") else "missing"

    result = {"thresholds": {"high": high, "low": low}, "items": len(items), "primary": {}, "secondary": {}}
    for label_key in ("faithful_majority", "faithful_unanimous"):
        tag = "majority" if label_key == "faithful_majority" else "unanimous"
        result["primary"][f"jev_material_error_{tag}"] = confusion(items, jev_me, label_key)
        result["secondary"][f"jev_full_pass_{tag}"] = confusion(items, jev_pass, label_key)
        by_sys = {s: confusion([i for i in items if i["system"] == s], jev_me, label_key) for s in SYSTEMS}
        result["secondary"][f"jev_material_error_by_system_{tag}"] = by_sys
    pos = [jev_by_id[i["item_id"]]["p_material_error"] for i in items
           if not i["faithful_majority"] and jev_by_id.get(i["item_id"], {}).get("p_material_error") is not None]
    neg = [jev_by_id[i["item_id"]]["p_material_error"] for i in items
           if i["faithful_majority"] and jev_by_id.get(i["item_id"], {}).get("p_material_error") is not None]
    result["primary"]["jev_material_error_auc_majority"] = auc(pos, neg)
    sample = [i for i in items if i["item_id"] in sample_ids]
    if sample and second_by_id:
        result["second_judge_sample"] = {
            "n": len(sample),
            "second_material_error_majority": confusion(sample, sec_me, "faithful_majority"),
            "jev_material_error_majority_same_items": confusion(sample, jev_me, "faithful_majority"),
            "note": "the sample oversamples faithful summaries; rates are within-label, not population rates",
        }
    return result


# ---- command line ---------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def _load_dataset():
    # Pinned project artifacts (hashes in configs/phase0/artifacts.json), not untrusted input.
    passages = pickle.load(open(DATASET / "passages.pickle", "rb"))
    references = pickle.load(open(DATASET / "reference_summaries.pickle", "rb"))
    return passages, references


def cmd_build(out: Path) -> int:
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    rows = list(csv.DictReader(open(HALLUCINATION_CSV, encoding="utf-8")))
    position_map = json.loads(POSITION_MAP.read_text(encoding="utf-8"))["mapping"]
    passages, references = _load_dataset()
    items, report = build_items(rows, position_map, passages, references, tok.decode)
    bad = check_prefix_clean(items, passages, references, tok.decode)
    report["prefix_check_failures"] = bad
    if bad:
        print(f"refusing: positions {bad} fail the prefix/reference check", file=sys.stderr)
        return 2
    cased = casing_items(items)
    _write_jsonl(out / "items.jsonl", items)
    _write_jsonl(out / "items-cased-gold.jsonl", cased)
    report["cased_gold_items"] = len(cased)
    (out / "build-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


FULL_PARQUET = ROOT / ".local" / "artifacts" / "xsum-full" / "test-00000-of-00001.parquet"


def cmd_full(out: Path) -> int:
    """Full article text per annotated bbcid, checked against the pinned split.

    Checks: the parquet summary equals the pinned reference at the mapped position, and the
    article's start equals the start of the 512-token prefix the judges saw."""
    import pyarrow.parquet as pq
    items = _read_jsonl(out / "items.jsonl")
    table = pq.read_table(FULL_PARQUET).to_pylist()
    by_id = {r["id"]: r for r in table}
    _, references = _load_dataset()
    full, problems = {}, []
    for it in items:
        b = it["bbcid"]
        if b in full:
            continue
        row = by_id.get(b)
        if row is None:
            problems.append((b, "missing"))
            continue
        if _alnum(row["summary"]) != _alnum(references[it["test_position"]]):
            problems.append((b, "summary differs"))
        if _alnum(it["source"])[:200] != _alnum(row["document"])[:200]:
            problems.append((b, "article start differs"))
        if _alnum(row["summary"])[:40] in _alnum(row["document"]):
            problems.append((b, "document contains the summary"))
        full[b] = row["document"]
    report = {"articles": len(full), "problems": problems,
              "mean_chars_full": sum(map(len, full.values())) / len(full),
              "mean_chars_prefix": sum(len(i["source"]) for i in items if i["system"] == "Gold") / len(full),
              "articles_longer_than_prefix": sum(
                  1 for i in items if i["system"] == "Gold"
                  and len(_alnum(full[i["bbcid"]])) > len(_alnum(i["source"])) + 20)}
    print(json.dumps(report, indent=2))
    if problems:
        return 2
    (out / "full-articles.json").write_text(json.dumps(full, ensure_ascii=False), encoding="utf-8")
    (out / "full-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_sample(out: Path) -> int:
    items = _read_jsonl(out / "items.jsonl")
    picked = stratified_sample(items)
    _write_jsonl(out / "second-sample.jsonl", [{"item_id": i["item_id"]} for i in picked])
    print(Counter(f"{i['system']}:{i['faithful_majority']}" for i in picked), len(picked))
    return 0


def _items_for(out: Path, which: str) -> list[dict]:
    items = _read_jsonl(out / "items.jsonl")
    if which == "all":
        return items
    if which == "cased-gold":
        return _read_jsonl(out / "items-cased-gold.jsonl")
    if which == "full-article":  # diagnostic (approved after the main run): the whole article as `source`
        full = json.loads((out / "full-articles.json").read_text(encoding="utf-8"))
        return [dict(i, item_id=i["item_id"] + ":full", source=full[i["bbcid"]]) for i in items]
    if which == "no-reference":  # post-hoc check (not pre-registered): is the judge anchored on `reference`?
        return [dict(i, item_id=i["item_id"] + ":noref", reference="") for i in items]
    ids = {r["item_id"] for r in _read_jsonl(out / "second-sample.jsonl")}
    return [i for i in items if i["item_id"] in ids]


def cmd_jev(out: Path, which: str, cap: float, dry_run: bool) -> int:
    from judge_cache import JudgeCache, SpendCapReached, SpendMeter, spent_from_cache
    from judge_jev import EstimateExceeded, estimate_cost, make_client, score_with_jev
    items = _items_for(out, which)
    cache = JudgeCache(out / "jev-cache.jsonl")
    meter = SpendMeter(cap_usd=cap, spent_usd=spent_from_cache(cache))
    est = sum(estimate_cost(i) for i in items)
    print(f"jev items={len(items)} estimated_cost_usd={est:.4f} spent_so_far={meter.spent_usd:.4f} cap={cap}")
    if dry_run:
        return 0
    try:
        records = score_with_jev(items, make_client(), cache, meter, payload_dir=out / "jev-payloads")
    except (SpendCapReached, EstimateExceeded) as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        records = exc.records
    _write_jsonl(out / f"jev-records-{which}.jsonl", records)
    print(f"records={len(records)} errors={sum(1 for r in records if r['error'])} spent={meter.spent_usd:.4f}")
    return 0


def cmd_second(out: Path, cap: float, dry_run: bool) -> int:
    from judge_cache import JudgeCache, SpendCapReached, SpendMeter, spent_from_cache
    from judge_second import make_client, run_second_judge, worst_case_cost
    items = _items_for(out, "sample")
    cache = JudgeCache(out / "second-cache.jsonl")
    meter = SpendMeter(cap_usd=cap, spent_usd=spent_from_cache(cache))
    worst = worst_case_cost(items)
    print(f"second items={len(items)} worst_case_usd={worst:.4f} spent_so_far={meter.spent_usd:.4f} cap={cap}")
    if dry_run:
        return 0
    if not meter.can_afford(worst):
        print("refusing: worst case exceeds the cap", file=sys.stderr)
        return 3
    try:
        records = run_second_judge(items, make_client(), cache, meter, out_dir=out)
    except SpendCapReached as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        return 3
    _write_jsonl(out / "second-records.jsonl", records)
    print(f"records={len(records)} errors={sum(1 for r in records if r.get('error'))} spent={meter.spent_usd:.4f}")
    return 0


def cmd_analyze(out: Path) -> int:
    from semantic_protocol import load_frozen_protocol
    protocol, problem = load_frozen_protocol(ROOT / "configs" / "phase1" / "semantic-protocol.json",
                                             "jev", ["xsum"])
    if problem:
        print(f"protocol problem: {problem}", file=sys.stderr)
        return 2
    items = _read_jsonl(out / "items.jsonl")
    jev = {r["item_id"]: r for r in _read_jsonl(out / "jev-records-all.jsonl")}
    second_path = out / "second-records.jsonl"
    second = {r["item_id"]: r for r in _read_jsonl(second_path)} if second_path.exists() else {}
    sample_ids = {r["item_id"] for r in _read_jsonl(out / "second-sample.jsonl")} \
        if (out / "second-sample.jsonl").exists() else set()
    result = analyze(items, jev, second, protocol["high"], protocol["low"], sample_ids)
    cased_path = out / "jev-records-cased-gold.jsonl"
    if cased_path.exists():
        cased = {r["item_id"]: r for r in _read_jsonl(cased_path)}
        gold = [i for i in items if i["system"] == "Gold"]
        diffs = [cased[g["item_id"] + ":cased"]["p_material_error"] - jev[g["item_id"]]["p_material_error"]
                 for g in gold if g["item_id"] + ":cased" in cased
                 and cased[g["item_id"] + ":cased"].get("p_material_error") is not None
                 and jev.get(g["item_id"], {}).get("p_material_error") is not None]
        flips = sum(1 for g in gold if g["item_id"] + ":cased" in cased
                    and three_way(cased[g["item_id"] + ":cased"].get("p_material_error"), protocol["high"], protocol["low"])
                    != three_way(jev.get(g["item_id"], {}).get("p_material_error"), protocol["high"], protocol["low"]))
        result["casing_check"] = {"n": len(diffs),
                                  "mean_p_material_error_cased_minus_lower": sum(diffs) / len(diffs) if diffs else None,
                                  "decision_changes": flips}
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["primary"], indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "full", "jev", "sample", "second", "analyze"))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--which", choices=("all", "cased-gold", "no-reference", "full-article"), default="all", help="jev: item set")
    p.add_argument("--cap-usd", type=float, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    if not out.resolve().relative_to((ROOT / "runs").resolve()).parts[0].startswith("p14-"):
        print("--out must be under runs/p14-*", file=sys.stderr)
        return 2
    if args.command in ("jev", "second") and (args.cap_usd is None or not args.cap_usd >= 0):
        print("--cap-usd is required", file=sys.stderr)
        return 2
    if args.command == "build":
        return cmd_build(out)
    if args.command == "full":
        return cmd_full(out)
    if args.command == "sample":
        return cmd_sample(out)
    if args.command == "jev":
        return cmd_jev(out, args.which, args.cap_usd, args.dry_run)
    if args.command == "second":
        return cmd_second(out, args.cap_usd, args.dry_run)
    return cmd_analyze(out)


if __name__ == "__main__":
    sys.exit(main())
