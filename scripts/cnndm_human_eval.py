"""CNN/DM judges versus FRANK human factuality labels.

Design: docs/superpowers/specs/2026-12-03-cnndm-judge-check-design.md (approved 2026-12-03, $8 cap).

Subcommands (outputs under runs/p14-cnndm-human-v1 unless --out is given):
  build    items and human labels from the pinned FRANK files (CNN/DM part only)
  sample   stratified second-judge sample: 28 per system x label, seed 20261203
  jev      Jev on an item set: full (primary), prefix512, blank-ref, gold
  second   second judge on the sample (full-article items)
  analyze  compare judge decisions with the human labels; apply the §6 rule

Items keep task "xsum", so the frozen summarization questions and request_hash are unchanged;
only the data differs. FRANK is MIT-licensed; the article texts are news content, kept under
.local/ and runs/ (not in git) and used for evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from xsum_human_eval import (  # noqa: E402
    _read_jsonl, _write_jsonl, auc, confusion, second_material, three_way,
)

FRANK_COMMIT = "80a88fb12cc0bfc17ff6ee2c5ebb0c4f4dd8a5f4"
FRANK = ROOT / ".local" / "artifacts" / "frank" / FRANK_COMMIT
FRANK_SHA256 = {
    "benchmark_data.json": "37b2871cf526cf7726f7cedf017f7abee0e826e709a91501ebbd7f9f644cdc05",
    "human_annotations.json": "7be2dfd49ad2f2582ab28578cce1dbf256fd46415a0f902a472421bca6fe31d2",
    "human_annotations_sentence.json": "a17c6fb1f66b14e3f2d2c11fa9037839a34fa6c3f4ac3932c1da6a4771ec111f",
}
DEFAULT_OUT = ROOT / "runs" / "p14-cnndm-human-v1"
SYSTEMS = ("bart", "bert_sum", "bus", "pgn", "s2s")  # FRANK's CNN/DM systems
INSTRUCTIONS = "summarize the source article"
PREFIX_LEN = 512
SAMPLE_SEED = 20261203
SAMPLE_PER_CELL = 28
WHICH = ("full", "prefix512", "blank-ref", "gold")


# ---- labels and items -----------------------------------------------------------------

def sentence_has_error(annotations: dict) -> bool:
    """At least 2 of 3 annotators (a strict majority in general) gave a label other than NoE."""
    flagged = sum(1 for labels in annotations.values() if any(l != "NoE" for l in labels))
    return flagged * 2 > len(annotations)


def summary_label(sentences: list[dict]) -> dict:
    """Primary: faithful if no sentence has a majority error. Sensitivity: every label is NoE."""
    majority_errors = sum(sentence_has_error(s) for s in sentences)
    unanimous = all(all(l == "NoE" for l in labels) for s in sentences for labels in s.values())
    annotators = sorted({len(s) for s in sentences})
    return {"faithful_majority": majority_errors == 0, "faithful_unanimous": unanimous,
            "error_sentences": majority_errors, "sentences": len(sentences), "annotators": annotators}


def build_items(bench: list[dict], human: list[dict], sentence_rows: list[dict]) -> tuple[list[dict], dict]:
    cnndm = {(h["hash"], h["model_name"]): h for h in human if h["dataset"] == "cnndm"}
    sents = {(s["hash"], s["model_name"]): s for s in sentence_rows}
    items, mismatch = [], []
    for b in bench:
        key = (b["hash"], b["model_name"])
        if key not in cnndm:
            continue
        lab = summary_label(sents[key]["summary_sentences_annotations"])
        factuality = cnndm[key]["Factuality"]
        if (factuality == 1.0) != lab["faithful_majority"]:
            mismatch.append({"hash": b["hash"], "system": b["model_name"], "Factuality": factuality,
                             "faithful_majority": lab["faithful_majority"]})
        items.append({
            "item_id": f"cnndm-human:{b['hash']}:{b['model_name']}",
            "task": "xsum", "dataset": "cnndm", "hash": b["hash"], "system": b["model_name"],
            "frank_split": b["split"], "input_id": b["hash"],
            "candidate_rank": SYSTEMS.index(b["model_name"]),
            "instructions": INSTRUCTIONS, "source": b["article"], "reference": b["reference"],
            "candidate": b["summary"], "factuality": factuality, **lab,
            "skip_reason": None, "dedupe_key": None,
        })
    report = {
        "items": len(items), "articles": len({i["hash"] for i in items}),
        "by_system_label": dict(sorted(Counter(
            f"{i['system']}:{'faithful' if i['faithful_majority'] else 'error'}" for i in items).items())),
        "faithful_majority": sum(i["faithful_majority"] for i in items),
        "faithful_unanimous": sum(i["faithful_unanimous"] for i in items),
        "by_frank_split": dict(Counter(i["frank_split"] for i in items)),
        "annotators_per_sentence": dict(Counter(str(i["annotators"]) for i in items)),
        "factuality_vs_majority_mismatches": len(mismatch), "mismatch_examples": mismatch[:10],
    }
    return items, report


def variant_items(items: list[dict], which: str, decode=None, encode=None) -> list[dict]:
    if which == "full":
        return items
    if which == "blank-ref":
        return [dict(i, item_id=i["item_id"] + ":blankref", reference="") for i in items]
    if which == "prefix512":
        out = []
        for i in items:
            ids = encode(i["source"])
            out.append(dict(i, item_id=i["item_id"] + ":prefix512", source=decode(ids[:PREFIX_LEN]),
                            source_truncated=len(ids) > PREFIX_LEN))
        return out
    if which == "gold":  # one per article: the reference highlights as the candidate, reference blank
        seen, out = set(), []
        for i in items:
            if i["hash"] in seen:
                continue
            seen.add(i["hash"])
            out.append(dict(i, item_id=f"cnndm-human:{i['hash']}:gold", system="gold", candidate=i["reference"],
                            reference="", faithful_majority=None, faithful_unanimous=None))
        return out
    raise ValueError(which)


def stratified_sample(items: list[dict], per_cell: int = SAMPLE_PER_CELL, seed: int = SAMPLE_SEED) -> list[dict]:
    """Up to per_cell items per (system, majority label); smaller cells are taken whole."""
    rng = random.Random(seed)
    picked = []
    for system in SYSTEMS:
        for faithful in (True, False):
            cell = sorted((i for i in items if i["system"] == system and i["faithful_majority"] == faithful),
                          key=lambda i: i["item_id"])
            rng.shuffle(cell)
            picked += cell[:per_cell]
    return picked


# ---- analysis -------------------------------------------------------------------------

def _spearman(xs: list[float], ys: list[float]) -> float | None:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda k: v[k])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def _relabel(c: dict) -> dict:
    """xsum_human_eval.confusion calls the non-faithful group 'hallucinated'; here it is 'error'."""
    out = dict(c)
    out["error"] = out.pop("hallucinated")
    return out


def judge_summary(items: list[dict], recs: dict, high: float, low: float) -> dict:
    def me(it):
        r = recs.get(it["item_id"])
        return three_way(r.get("p_material_error"), high, low) if r and not r.get("error") else "missing"

    out = {}
    for label_key, tag in (("faithful_majority", "majority"), ("faithful_unanimous", "unanimous")):
        out[tag] = _relabel(confusion(items, me, label_key))
        out[f"by_system_{tag}"] = {s: _relabel(confusion([i for i in items if i["system"] == s], me, label_key))
                                   for s in SYSTEMS}
    # Post hoc, outside the §6 rule: FRANK's own summary score as the label (Factuality == 1.0).
    # It disagrees with the pre-registered majority rule on 46 of 1,250 summaries (build report).
    frank_items = [dict(i, faithful_frank=i["factuality"] == 1.0) for i in items]
    out["posthoc_frank_factuality_label"] = _relabel(confusion(frank_items, me, "faithful_frank"))
    out["by_frank_split_majority"] = {sp: _relabel(confusion([i for i in items if i["frank_split"] == sp], me,
                                                             "faithful_majority"))
                                      for sp in sorted({i["frank_split"] for i in items})}
    scored = [(i, recs[i["item_id"]]["p_material_error"]) for i in items
              if recs.get(i["item_id"], {}).get("p_material_error") is not None]
    out["auc_majority"] = auc([p for i, p in scored if not i["faithful_majority"]],
                              [p for i, p in scored if i["faithful_majority"]])
    out["spearman_one_minus_p_material_error_vs_factuality"] = _spearman(
        [1 - p for _, p in scored], [i["factuality"] for i, _ in scored])
    return out


def decision(primary: dict) -> dict:
    fp, ff = primary["false_pass_rate"], primary["false_fail_rate"]
    c1 = fp is not None and fp <= 0.02
    c2 = ff is not None and ff <= 0.20
    return {"false_pass_rate": fp, "condition_1_false_pass_le_2pct": c1,
            "false_fail_rate": ff, "condition_2_false_fail_le_20pct": c2,
            "cnndm_may_enter_semantic_scoring": c1 and c2}


# ---- command line ---------------------------------------------------------------------

def _check_frank() -> str | None:
    for name, want in FRANK_SHA256.items():
        got = hashlib.sha256((FRANK / name).read_bytes()).hexdigest()
        if got != want:
            return f"{name}: sha256 {got} != pinned {want}"
    return None


def cmd_build(out: Path) -> int:
    problem = _check_frank()
    if problem:
        print(f"refusing: {problem}", file=sys.stderr)
        return 2
    load = lambda n: json.loads((FRANK / n).read_text(encoding="utf-8"))
    items, report = build_items(load("benchmark_data.json"), load("human_annotations.json"),
                                load("human_annotations_sentence.json"))
    report.update(frank_commit=FRANK_COMMIT, frank_sha256=FRANK_SHA256)
    _write_jsonl(out / "items.jsonl", items)
    (out / "build-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _items_for(out: Path, which: str) -> list[dict]:
    items = _read_jsonl(out / "items.jsonl")
    if which == "sample":
        ids = {r["item_id"] for r in _read_jsonl(out / "second-sample.jsonl")}
        return [i for i in items if i["item_id"] in ids]
    if which == "prefix512":
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        return variant_items(items, which, decode=tok.decode, encode=lambda s: tok(s)["input_ids"])
    return variant_items(items, which)


def cmd_sample(out: Path) -> int:
    picked = stratified_sample(_read_jsonl(out / "items.jsonl"))
    _write_jsonl(out / "second-sample.jsonl", [{"item_id": i["item_id"]} for i in picked])
    print(dict(sorted(Counter(f"{i['system']}:{i['faithful_majority']}" for i in picked).items())), len(picked))
    return 0


def cmd_jev(out: Path, which: str, cap: float, dry_run: bool) -> int:
    from judge_cache import JudgeCache, SpendCapReached, SpendMeter, spent_from_cache
    from judge_jev import EstimateExceeded, estimate_cost, make_client, score_with_jev
    items = _items_for(out, which)
    cache = JudgeCache(out / "jev-cache.jsonl")
    meter = SpendMeter(cap_usd=cap, spent_usd=spent_from_cache(cache))
    est = sum(estimate_cost(i) for i in items)
    print(f"jev which={which} items={len(items)} estimated_cost_usd={est:.4f} "
          f"spent_so_far={meter.spent_usd:.4f} cap={cap}")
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
    protocol, problem = load_frozen_protocol(ROOT / "configs" / "phase1" / "semantic-protocol.json", "jev", ["xsum"])
    if problem:
        print(f"protocol problem: {problem}", file=sys.stderr)
        return 2
    high, low = protocol["high"], protocol["low"]
    items = _read_jsonl(out / "items.jsonl")
    recs = lambda w: ({r["item_id"]: r for r in _read_jsonl(out / f"jev-records-{w}.jsonl")}
                      if (out / f"jev-records-{w}.jsonl").exists() else None)
    full = recs("full")
    result = {"thresholds": {"high": high, "low": low}, "items": len(items)}
    result["primary_full_article"] = judge_summary(items, full, high, low)
    result["decision"] = decision(result["primary_full_article"]["majority"])
    for which, suffix in (("prefix512", ":prefix512"), ("blank-ref", ":blankref")):
        r = recs(which)
        if r:
            remapped = {k[: -len(suffix)]: v for k, v in r.items()}
            result[f"secondary_{which}"] = judge_summary(items, remapped, high, low)
    gold = recs("gold")
    if gold:
        d = Counter(three_way(r.get("p_material_error"), high, low) if not r.get("error") else "missing"
                    for r in gold.values())
        result["gold_reference_side_check"] = {"n": len(gold), "material_error_decisions": dict(d),
                                               "note": "no human labels; diagnostic only"}
    second_path = out / "second-records.jsonl"
    if second_path.exists():
        second = {r["item_id"]: r for r in _read_jsonl(second_path)}
        sample = [i for i in items if i["item_id"] in second]
        sec = lambda it: (second_material(second[it["item_id"]].get("answers"))
                          if not second[it["item_id"]].get("error") else "missing")
        jme = lambda it: three_way(full.get(it["item_id"], {}).get("p_material_error"), high, low)
        result["second_judge_sample"] = {
            "n": len(sample),
            "second_material_error_majority": _relabel(confusion(sample, sec, "faithful_majority")),
            "jev_material_error_majority_same_items": _relabel(confusion(sample, jme, "faithful_majority")),
            "note": "28 per system x label; faithful oversampled, so rates are within-label",
        }
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["decision"], indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "sample", "jev", "second", "analyze"))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--which", choices=WHICH, default="full", help="jev: item set")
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
    if args.command == "sample":
        return cmd_sample(out)
    if args.command == "jev":
        return cmd_jev(out, args.which, args.cap_usd, args.dry_run)
    if args.command == "second":
        return cmd_second(out, args.cap_usd, args.dry_run)
    return cmd_analyze(out)


if __name__ == "__main__":
    sys.exit(main())
