"""P1.8 second-judge decision rule (docs/superpowers/specs/2026-12-03-wmt-years-design.md).

Per year at K in (1, 4, 16, 64): Jev-scored pass-within-K (lower bound) and the upper bound
that counts every input with a pruned uncertain item (uncertain, ranked before the pool's first
confident Jev pass) as passing. The second judge is needed for a year if upper - lower at K=64
exceeds 2 points. Prints the pruned-item count and its estimated second-judge cost.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from semantic_protocol import decide_jev  # noqa: E402

HIGH, LOW = 0.8, 0.2
SECOND_COST = 0.0066  # USD per item, Phase 1 average


def year_bounds(records_path: Path) -> dict:
    by_input: dict[int, dict[int, str]] = {}
    for line in records_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if not r["item_id"].startswith("wmt14:"):
            continue
        _, _, inp, _, rank = r["item_id"].split(":")
        if r.get("error") or r.get("p_task_valid") is None:
            d = "uncertain"
        else:
            d = decide_jev(r["p_task_valid"], r["p_material_error"], HIGH, LOW)
        by_input.setdefault(int(inp), {})[int(rank)] = d
    out = {"inputs": len(by_input)}
    pruned = []
    for inp, ranks in by_input.items():
        first_pass = min((k for k, d in ranks.items() if d == "pass"), default=64)
        pruned += [(inp, k) for k, d in ranks.items() if d == "uncertain" and k < first_pass]
    for K in (1, 4, 16, 64):
        lo = sum(any(ranks.get(k) == "pass" for k in range(K)) for ranks in by_input.values())
        hi = sum(any(ranks.get(k) in ("pass", "uncertain") for k in range(K)) for ranks in by_input.values())
        n = len(by_input)
        out[f"K{K}"] = {"jev_scored": round(lo / n, 4), "upper": round(hi / n, 4), "gap_pts": round(100 * (hi - lo) / n, 1)}
    out["pruned_uncertain_items"] = len(pruned)
    out["second_judge_needed"] = out["K64"]["gap_pts"] > 2.0
    out["est_second_cost_usd"] = round(len(pruned) * SECOND_COST, 2)
    return out


def main() -> int:
    years = sys.argv[1:] or ["15", "16", "17", "18", "19"]
    result = {}
    for y in years:
        path = ROOT / "runs" / f"p14-wmt{y}-jev-v1" / "records.jsonl"
        if path.exists():
            result[f"wmt{y}"] = year_bounds(path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
