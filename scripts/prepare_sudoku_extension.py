"""Prepare the P1.7 harder-Sudoku test sets for the released Sudoku-hard checkpoint.

Design: docs/superpowers/specs/2026-12-03-sudoku-harder-design.md.

Sets (200 puzzles each, task "sudoku-hard", split "test", same token format as the release):
  x25    released hard test puzzles 0-199 with clues removed down to 25, unique solution kept
  ext30  sapientinc/sudoku-extreme test puzzles with 30-36 clues (training clue range)
  ext23  sapientinc/sudoku-extreme test puzzles with 23-27 clues (below it)

Every puzzle must have exactly one solution, and its answer must match. Outputs go to
.local/artifacts/phase1-ext/prepared/<set>/ (write-once).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from prepare_phase1_dev import count_solutions, jsonl_bytes, write_once  # noqa: E402

HARD = ROOT / ".local" / "artifacts" / "datasets" / "sudoku" / "hard"
EXTREME = ROOT / ".local" / "artifacts" / "sudoku-extreme" / "test-0000.parquet"
EXTREME_SHA256 = "2a4c2e75f3af2326dc745a509d10db6a3bdae9fc3bfa8d523727676525d45e7a"
OUTPUT = ROOT / ".local" / "artifacts" / "phase1-ext" / "prepared"
SEED = 20261203
N = 200
TARGET_CLUES = 25
SETS = {"ext30": (30, 36), "ext23": (23, 27)}


def to_tokens(cells: list[int]) -> list[int]:
    """81 cells (0 = blank) -> release format: 11, rows separated by 10, 11."""
    out = [11]
    for r in range(9):
        if r:
            out.append(10)
        out += cells[9 * r:9 * r + 9]
    return out + [11]


def from_tokens(tokens: list[int]) -> list[int]:
    return [t for t in tokens if t not in (10, 11)]


def reference_text(solution: list[int]) -> str:
    return "|".join("".join(map(str, solution[9 * r:9 * r + 9])) for r in range(9))


def remove_clues(cells: list[int], target: int, rng: random.Random) -> list[int] | None:
    """Remove clues in random order while the solution stays unique; None if target unreachable."""
    board = list(cells)
    order = [i for i, v in enumerate(board) if v]
    rng.shuffle(order)
    for i in order:
        if sum(1 for v in board if v) <= target:
            break
        saved, board[i] = board[i], 0
        if count_solutions(board) != 1:
            board[i] = saved
    return board if sum(1 for v in board if v) == target else None


def solve_matches(cells: list[int], solution: list[int]) -> bool:
    return count_solutions(cells) == 1 and all(c in (0, s) for c, s in zip(cells, solution)) \
        and sorted(solution[:9]) == list(range(1, 10))


def build_x25() -> tuple[list[list[int]], list[list[int]], dict]:
    puzzles = pickle.load(open(HARD / "puzzles.pickle", "rb"))  # pinned release artifact
    solutions = pickle.load(open(HARD / "solutions.pickle", "rb"))
    out_p, out_s, failed = [], [], []
    for i in range(N):
        cells = from_tokens(list(puzzles[i]))
        sol = [t for t in solutions[i] if t != 10]
        reduced = remove_clues(cells, TARGET_CLUES, random.Random(SEED * 1000 + i))
        if reduced is None or not solve_matches(reduced, sol):
            failed.append(i)
            continue
        out_p.append(reduced)
        out_s.append(sol)
    return out_p, out_s, {"source": "released sudoku/hard test puzzles 0-199, clues removed",
                          "target_clues": TARGET_CLUES, "seed": SEED, "failed_positions": failed,
                          "released_positions": [i for i in range(N) if i not in failed]}


def build_extreme(name: str, released_grids: set[str]) -> tuple[list, list, dict]:
    import pyarrow.parquet as pq
    if hashlib.sha256(EXTREME.read_bytes()).hexdigest() != EXTREME_SHA256:
        raise ValueError("sudoku-extreme parquet hash differs from the pinned one")
    lo, hi = SETS[name]
    rows = pq.read_table(EXTREME).to_pylist()
    pool = [r for r in rows if lo <= sum(ch not in ".0" for ch in r["question"]) <= hi]
    rng = random.Random(SEED + lo)
    rng.shuffle(pool)
    out_p, out_s, meta_rows, rejected = [], [], [], 0
    for r in pool:
        if len(out_p) == N:
            break
        cells = [0 if ch in ".0" else int(ch) for ch in r["question"]]
        sol = [int(ch) for ch in r["answer"]]
        if r["answer"] in released_grids or not solve_matches(cells, sol):
            rejected += 1
            continue
        out_p.append(cells)
        out_s.append(sol)
        meta_rows.append({"source": r["source"], "rating": r["rating"],
                          "clues": sum(1 for v in cells if v)})
    return out_p, out_s, {"source": "sapientinc/sudoku-extreme test split (parquet export)",
                          "parquet_sha256": EXTREME_SHA256, "clue_range": [lo, hi],
                          "pool_size": len(pool), "seed": SEED + lo, "rejected_while_drawing": rejected,
                          "rows": meta_rows}


def write_set(name: str, puzzles: list, solutions: list, spec: dict[str, Any]) -> dict:
    inputs = [{"task": "sudoku-hard", "split": "test", "input_id": i, "source": to_tokens(p)}
              for i, p in enumerate(puzzles)]
    refs = [{"task": "sudoku-hard", "split": "test", "input_id": i,
             "example_id": f"sudoku-hard:test:{i}", "reference_id": f"sudoku-hard:test:{i}",
             "text": reference_text(s)} for i, s in enumerate(solutions)]
    d = OUTPUT / name
    hashes = {"inputs": write_once(d / "inputs.jsonl", jsonl_bytes(inputs)),
              "refs": write_once(d / "references.jsonl", jsonl_bytes(refs))}
    clues = [sum(1 for v in p if v) for p in puzzles]
    manifest = {"task": "sudoku-hard", "split": "test", "set": name, "count": len(inputs),
                "source": spec, "clues_min": min(clues), "clues_max": max(clues),
                "clues_mean": sum(clues) / len(clues),
                "input_sha256": hashes["inputs"], "reference_sha256": hashes["refs"]}
    write_once(d / "dataset-manifest.json",
               (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return {k: v for k, v in manifest.items() if k != "source"}


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    solutions = pickle.load(open(HARD / "solutions.pickle", "rb"))
    released = {"".join(str(t) for t in s if t != 10) for s in solutions}
    p, s, spec = build_x25()
    print(json.dumps(write_set("x25", p, s, spec)))
    for name in SETS:
        p, s, spec = build_extreme(name, released)
        print(json.dumps(write_set(name, p, s, spec)), "rejected", spec["rejected_while_drawing"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
