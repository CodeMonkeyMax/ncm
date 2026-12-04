"""Generate Sudoku training data for the T0/T1 runs (training plan, sections 3.2 and 3.3).

Each puzzle: a random solved grid (randomised backtracking), then clues removed in random
order while the solution stays unique, until the target clue count is reached exactly
(grids that get stuck above the target are discarded and redrawn).

Excluded grids (contamination guard): the 2000 released solution grids (all levels share them),
and the grids of the P1.7 sets x25, ext30 and ext23. Records the clue histogram.

Output: .local/artifacts/sudoku-train/<name>/{train,dev}.jsonl with
{"puzzle": "81 digits, 0 = blank", "solution": "81 digits", "clues": n}, plus manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from prepare_phase1_dev import count_solutions  # noqa: E402

OUT = ROOT / ".local" / "artifacts" / "sudoku-train"


def random_grid(rng: random.Random) -> list[int]:
    board = [0] * 81

    def ok(cell, v):
        r, c = divmod(cell, 9)
        if any(board[r * 9 + j] == v for j in range(9)) or any(board[i * 9 + c] == v for i in range(9)):
            return False
        br, bc = r // 3 * 3, c // 3 * 3
        return all(board[(br + i) * 9 + bc + j] != v for i in range(3) for j in range(3))

    def fill(cell=0):
        if cell == 81:
            return True
        digits = list(range(1, 10))
        rng.shuffle(digits)
        for v in digits:
            if ok(cell, v):
                board[cell] = v
                if fill(cell + 1):
                    return True
        board[cell] = 0
        return False

    fill()
    return board


def make_puzzle(seed: int, clue_choices: tuple[int, ...]):
    rng = random.Random(seed)
    target = rng.choice(clue_choices)
    while True:
        sol = random_grid(rng)
        board = list(sol)
        order = list(range(81))
        rng.shuffle(order)
        clues = 81
        for i in order:
            if clues == target:
                break
            saved, board[i] = board[i], 0
            if count_solutions(board) != 1:
                board[i] = saved
            else:
                clues -= 1
        if clues == target:
            return "".join(map(str, board)), "".join(map(str, sol)), target


def _work(job):
    return make_puzzle(*job)


def excluded_grids(include_train_sets: bool = False) -> set[str]:
    grids = set()
    if include_train_sets:  # Phase 2 eval sets must not share grids with any T0/T1 training data
        for path in sorted(OUT.glob("*/*.jsonl")):
            for line in open(path, encoding="utf-8"):
                grids.add(json.loads(line)["solution"])
    # Pinned release artifact (hash-checked), not untrusted input.
    for level in ("easy", "medium", "hard"):
        sols = pickle.load(open(ROOT / ".local/artifacts/datasets/sudoku" / level / "solutions.pickle", "rb"))
        grids |= {"".join(str(t) for t in s if t != 10) for s in sols}
    for name in ("x25", "ext30", "ext23"):
        for line in open(ROOT / ".local/artifacts/phase1-ext/prepared" / name / "references.jsonl", encoding="utf-8"):
            grids.add(json.loads(line)["text"].replace("|", ""))
    return grids


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--clues", required=True, help="clue counts, e.g. 30 or 23-30 (uniform over the range)")
    p.add_argument("--train", type=int, default=48000)
    p.add_argument("--dev", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--exclude-train-sets", action="store_true",
                   help="also exclude every grid in existing sudoku-train sets (for evaluation sets)")
    a = p.parse_args()
    lo, _, hi = a.clues.partition("-")
    choices = tuple(range(int(lo), int(hi or lo) + 1))
    out = OUT / a.name
    if out.exists():
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2
    excluded = excluded_grids(a.exclude_train_sets)
    need = a.train + a.dev
    rows, seen, rejected = [], set(), Counter()
    started = time.time()
    next_seed = a.seed * 1000
    with Pool(a.workers) as pool:
        while len(rows) < need:
            jobs = [(next_seed + i, choices) for i in range(min(2000, (need - len(rows)) + 200))]
            next_seed += len(jobs)
            for puzzle, sol, clues in pool.imap(_work, jobs, chunksize=20):
                if len(rows) >= need:
                    break
                if sol in excluded:
                    rejected["excluded_grid"] += 1
                    continue
                if sol in seen:
                    rejected["duplicate_grid"] += 1
                    continue
                seen.add(sol)
                rows.append({"puzzle": puzzle, "solution": sol, "clues": clues})
            print(f"  {len(rows)}/{need} in {time.time() - started:.0f}s", flush=True)
    out.mkdir(parents=True)
    dev, train = rows[:a.dev], rows[a.dev:]
    hashes = {}
    for split, data in (("train", train), ("dev", dev)):
        blob = "".join(json.dumps(r) + "\n" for r in data).encode("utf-8")
        (out / f"{split}.jsonl").write_bytes(blob)
        hashes[split] = hashlib.sha256(blob).hexdigest()
    manifest = {"name": a.name, "clue_choices": list(choices), "train": len(train), "dev": len(dev),
                "seed": a.seed, "excluded_grids": len(excluded),
                "excluded_train_sets": a.exclude_train_sets, "rejected": dict(rejected),
                "clue_histogram_train": dict(sorted(Counter(r["clues"] for r in train).items())),
                "sha256": hashes, "seconds": round(time.time() - started, 1),
                "method": "random solved grid; remove clues in random order while unique; exact target"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
