"""P1.8 human check: the semantic judges against WMT de-en Direct Assessment (DA) scores.

Design: docs/superpowers/specs/2026-12-03-wmt-years-design.md ("Human check").

  build    draw 400 de-en segments (newstest2017-2019, news) stratified by DA z quartile
  jev      score them with Jev (frozen protocol questions, task wmt14)
  second   score them with the second judge (Message Batches)
  analyze  rank correlation with DA z, AUC top vs bottom quartile, pass rate per quartile

The items are MT system outputs scored by WMT annotators, not NCM output. Outputs go to
runs/p14-wmt-da-v1/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from xsum_human_eval import _read_jsonl, _write_jsonl, auc, wilson  # noqa: E402

DA_CSV = ROOT / ".local" / "artifacts" / "wmt-da" / "train.csv"
DA_SHA256 = "040f8471e46440a5a1af2691df5199df3bc120d34f3cb8e765bbc91e36410b48"
DEFAULT_OUT = ROOT / "runs" / "p14-wmt-da-v1"
YEARS = ("2017", "2018", "2019")
PER_QUARTILE = 100
SEED = 20261203
MIN_ANNOTATORS = 2
INSTRUCTIONS = "translate the source sentence"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def quartile_edges(values: list[float]) -> tuple[float, float, float]:
    s = sorted(values)
    return tuple(s[int(len(s) * q)] for q in (0.25, 0.5, 0.75))  # type: ignore[return-value]


def quartile(z: float, edges) -> int:
    return sum(z >= e for e in edges)  # 0 = lowest DA, 3 = highest


def draw(rows: list[dict], per_quartile: int = PER_QUARTILE, seed: int = SEED) -> tuple[list[dict], dict]:
    edges = quartile_edges([r["z"] for r in rows])
    by_q: dict[int, list[dict]] = {q: [] for q in range(4)}
    for r in rows:
        by_q[quartile(r["z"], edges)].append(r)
    rng = random.Random(seed)
    picked = []
    for q in range(4):
        pool = sorted(by_q[q], key=lambda r: r["key"])
        rng.shuffle(pool)
        picked += [dict(r, quartile=q) for r in pool[:per_quartile]]
    return picked, {"edges": edges, "pool_per_quartile": {q: len(v) for q, v in by_q.items()}}


def cmd_build(out: Path) -> int:
    if _sha256(DA_CSV) != DA_SHA256:
        print("DA csv hash differs from the pinned one", file=sys.stderr)
        return 2
    csv.field_size_limit(10 ** 9)
    rows, seen, annot = [], set(), Counter()
    with open(DA_CSV, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["lp"] != "de-en" or r["year"] not in YEARS or r["domain"] != "news":
                continue
            n_ann = int(float(r["annotators"] or 0))
            annot[n_ann] += 1
            if n_ann < MIN_ANNOTATORS or not r["mt"].strip() or not r["ref"].strip():
                continue
            key = hashlib.sha256(json.dumps([r["src"], r["mt"]], ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            rows.append({"key": key, "year": r["year"], "src": r["src"], "mt": r["mt"], "ref": r["ref"],
                         "z": float(r["score"]), "raw": float(r["raw"]), "annotators": n_ann})
    picked, info = draw(rows)
    items = [{
        "item_id": f"wmt-da:{p['year']}:{p['key'][:16]}", "task": "wmt14", "instructions": INSTRUCTIONS,
        "source": p["src"], "reference": p["ref"], "candidate": p["mt"],
        "da_z": p["z"], "da_raw": p["raw"], "annotators": p["annotators"], "year": p["year"],
        "quartile": p["quartile"], "input_id": i, "candidate_rank": 0,
        "skip_reason": None, "dedupe_key": None,
    } for i, p in enumerate(picked)]
    _write_jsonl(out / "items.jsonl", items)
    report = {"da_csv_sha256": DA_SHA256, "years": YEARS, "min_annotators": MIN_ANNOTATORS,
              "rows_by_annotator_count": dict(sorted(annot.items())), "eligible_rows": len(rows),
              "z_quartile_edges": info["edges"], "pool_per_quartile": info["pool_per_quartile"],
              "items": len(items), "by_year": Counter(i["year"] for i in items), "seed": SEED}
    (out / "build-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_jev(out: Path, cap: float, dry_run: bool) -> int:
    from judge_cache import JudgeCache, SpendCapReached, SpendMeter, spent_from_cache
    from judge_jev import EstimateExceeded, estimate_cost, make_client, score_with_jev
    items = _read_jsonl(out / "items.jsonl")
    cache = JudgeCache(out / "jev-cache.jsonl")
    meter = SpendMeter(cap_usd=cap, spent_usd=spent_from_cache(cache))
    print(f"jev items={len(items)} estimate={sum(estimate_cost(i) for i in items):.4f} "
          f"spent_so_far={meter.spent_usd:.4f} cap={cap}")
    if dry_run:
        return 0
    try:
        records = score_with_jev(items, make_client(), cache, meter, payload_dir=out / "jev-payloads")
    except (SpendCapReached, EstimateExceeded) as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        records = exc.records
    _write_jsonl(out / "jev-records.jsonl", records)
    print(f"records={len(records)} errors={sum(1 for r in records if r['error'])} spent={meter.spent_usd:.4f}")
    return 0


def cmd_second(out: Path, cap: float, dry_run: bool) -> int:
    from judge_cache import JudgeCache, SpendCapReached, SpendMeter, spent_from_cache
    from judge_second import make_client, run_second_judge, worst_case_cost
    items = _read_jsonl(out / "items.jsonl")
    cache = JudgeCache(out / "second-cache.jsonl")
    meter = SpendMeter(cap_usd=cap, spent_usd=spent_from_cache(cache))
    worst = worst_case_cost(items)
    print(f"second items={len(items)} worst_case={worst:.4f} spent_so_far={meter.spent_usd:.4f} cap={cap}")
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


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else None


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    denom = ((conc + disc + tx) * (conc + disc + ty)) ** 0.5
    return (conc - disc) / denom if denom else None


def analyze(items: list[dict], jev: dict, second: dict, high: float, low: float) -> dict:
    from semantic_protocol import decide_jev
    ok = [i for i in items if i["item_id"] in jev and not jev[i["item_id"]].get("error")
          and jev[i["item_id"]].get("p_equivalent") is not None]
    z = [i["da_z"] for i in ok]
    p_eq = [jev[i["item_id"]]["p_equivalent"] for i in ok]
    p_clean = [1 - jev[i["item_id"]]["p_material_error"] for i in ok]

    def jev_decision(i):
        r = jev[i["item_id"]]
        return decide_jev(r["p_task_valid"], r["p_material_error"], high, low)

    def second_decision(i):
        r = second.get(i["item_id"])
        return (r.get("decision") or "missing") if r and not r.get("error") else "missing"

    per_q = {}
    for q in range(4):
        qi = [i for i in ok if i["quartile"] == q]
        row = {"n": len(qi), "mean_da_z": sum(i["da_z"] for i in qi) / len(qi) if qi else None}
        for name, fn in (("jev", jev_decision), ("second", second_decision)):
            if name == "second" and not second:
                continue
            c = Counter(fn(i) for i in qi)
            row[name] = dict(c)
            row[f"{name}_pass_rate"] = c["pass"] / len(qi) if qi else None
            row[f"{name}_pass_ci95"] = wilson(c["pass"], len(qi))
        per_q[q] = row
    top = [jev[i["item_id"]]["p_equivalent"] for i in ok if i["quartile"] == 3]
    bottom = [jev[i["item_id"]]["p_equivalent"] for i in ok if i["quartile"] == 0]
    result = {
        "thresholds": {"high": high, "low": low}, "items": len(items), "scored": len(ok),
        "spearman_p_equivalent_vs_da_z": spearman(p_eq, z),
        "kendall_tau_b_p_equivalent_vs_da_z": kendall_tau_b(p_eq, z),
        "spearman_one_minus_p_material_error_vs_da_z": spearman(p_clean, z),
        "auc_p_equivalent_top_vs_bottom_quartile": auc(top, bottom),
        "per_quartile": per_q,
    }
    if second:
        both = [i for i in ok if second_decision(i) in ("pass", "fail") and jev_decision(i) in ("pass", "fail")]
        result["jev_vs_second_confident"] = {
            "n": len(both), "agree": sum(jev_decision(i) == second_decision(i) for i in both)}
    return result


def cmd_analyze(out: Path) -> int:
    from semantic_protocol import load_frozen_protocol
    protocol, problem = load_frozen_protocol(ROOT / "configs" / "phase1" / "semantic-protocol.json",
                                             "jev", ["wmt14"])
    if problem:
        print(f"protocol problem: {problem}", file=sys.stderr)
        return 2
    items = _read_jsonl(out / "items.jsonl")
    jev = {r["item_id"]: r for r in _read_jsonl(out / "jev-records.jsonl")}
    sp = out / "second-records.jsonl"
    second = {r["item_id"]: r for r in _read_jsonl(sp)} if sp.exists() else {}
    result = analyze(items, jev, second, protocol["high"], protocol["low"])
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "jev", "second", "analyze"))
    p.add_argument("--out", default=str(DEFAULT_OUT))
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
    out.mkdir(parents=True, exist_ok=True)
    return {"build": lambda: cmd_build(out), "jev": lambda: cmd_jev(out, args.cap_usd, args.dry_run),
            "second": lambda: cmd_second(out, args.cap_usd, args.dry_run),
            "analyze": lambda: cmd_analyze(out)}[args.command]()


if __name__ == "__main__":
    sys.exit(main())
