"""Phase 2 (rev 2, §4): convert the generated 25-clue set into sampler inputs.

Reads .local/artifacts/sudoku-train/p2-c25/{train,dev}.jsonl (made by make_sudoku_train.py with
--exclude-train-sets; its "train" split is the Phase 2 TEST set) and writes
.local/artifacts/phase1-ext/prepared/{c25-test,c25-dev}/ (write-once), re-checking that every
puzzle has exactly one solution, equal to the stored one, and exactly 25 clues.

Note: the generator's per-puzzle seeds (seed*1000 + i) overlapped T0's seed range, so it redrew
T0 grids; the exclusion guard rejected all 2,032 of them (see the set's manifest.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from prepare_phase1_dev import count_solutions  # noqa: E402
from prepare_sudoku_extension import solve_matches, write_set  # noqa: E402

SRC = SCRIPTS.parent / ".local" / "artifacts" / "sudoku-train" / "p2-c25"


def main() -> int:
    manifest = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    for split, name in (("train", "c25-test"), ("dev", "c25-dev")):
        rows = [json.loads(l) for l in open(SRC / f"{split}.jsonl", encoding="utf-8")]
        puzzles = [[int(c) for c in r["puzzle"]] for r in rows]
        solutions = [[int(c) for c in r["solution"]] for r in rows]
        for p, s in zip(puzzles, solutions):
            assert sum(1 for v in p if v) == 25, "clue count"
            assert count_solutions(list(p)) == 1 and solve_matches(p, s), "unique solution"
        spec = {"generator": "scripts/make_sudoku_train.py --name p2-c25 --clues 25 --train 200 --dev 50 "
                             "--seed 20261205 --exclude-train-sets",
                "source_split": split, "source_sha256": manifest["sha256"][split],
                "excluded_grids": manifest["excluded_grids"], "rejected": manifest["rejected"]}
        print(json.dumps(write_set(name, puzzles, solutions, spec)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
