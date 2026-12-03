"""Post-hoc check: does a reference-free validity selector match the oracle on a Sudoku pool?

Writes selector-check.json into the run directory. The selector picks any candidate that is a
valid grid and keeps every clue; it never reads the reference.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from metrics import score_run
from prepare_phase1_dev import count_solutions

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--greedy-run-id", required=True, help="run whose contexts hold the puzzles")
    args = parser.parse_args()
    run_dir = ROOT / "runs" / args.run_id
    per_candidate = score_run(run_dir)["metrics"]["per_candidate"]
    pools = defaultdict(list)
    for row in per_candidate:
        pools[row["example_id"]].append(row)
    passes = lambda r: r["valid_grid"] and r["preserves_clues"]
    contexts = [json.loads(line) for line in
                (ROOT / "runs" / args.greedy_run_id / "contexts.jsonl").open(encoding="utf-8")]
    not_unique = [c["example_id"] for c in contexts
                  if count_solutions([t for t in c["source_token_ids"] if t not in (10, 11)]) != 1]
    result = {
        "run_id": args.run_id,
        "puzzles": len(pools),
        "puzzles_without_unique_solution": not_unique,
        "valid_grids_breaking_clues": sum(r["valid_grid"] and not r["preserves_clues"] for r in per_candidate),
        "selector_passes_but_not_exact": sum(passes(r) and not r["exact_solution"] for r in per_candidate),
        "selector_solved_pools": sum(any(passes(r) for r in pool) and
                                     all(r["exact_solution"] for r in pool if passes(r))
                                     for pool in pools.values()),
        "oracle_solved_pools": sum(any(r["exact_solution"] for r in pool) for pool in pools.values()),
    }
    (run_dir / "selector-check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
