"""Phase 2 reference-free selectors S1-S3 (docs/superpowers/specs/2026-12-03-phase2-selectors-design.md §3).

- S1 majority: most frequent exact text. Ties go to the tied text with the best S2 score.
- S2 MBR: the candidate with the highest mean utility to the other K-1 candidates (duplicates count).
- S3 diversity-aware MBR: S2 over the distinct texts, each counted once.
Utility: sentence chrF (hypothesis = the candidate, reference = the other one) for WMT; for Sudoku the
share of the 81 cells on which two grids agree (a malformed grid agrees with nothing).
Final tie-break everywhere: the lowest candidate rank. Candidates with a generation error or no text
are never selected; a pool with none left selects nothing.

Leak guard: selection reads a run's candidates.jsonl and nothing else. The CLI never opens
references.jsonl; tests check that its output is the same with the references removed or corrupted.
Scoring the selections against references is a separate step, done on test only after the selector
and its settings are frozen on dev.

CLI: python scripts/phase2_selectors.py --run-id <pool run> --task wmt|sudoku --out runs/p2-<name>
writes <out>/selections.jsonl (one row per input x K x selector) and <out>/selection-spec.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 4, 16, 64)
SELECTORS = ("S1_majority", "S2_mbr", "S3_mbr_unique")

Utility = Callable[[str, str], float]


def sudoku_cells(text: str) -> str | None:
    cells = text.replace("|", "")
    return cells if len(cells) == 81 and cells.isdigit() else None


def sudoku_utility(a: str, b: str) -> float:
    ca, cb = sudoku_cells(a), sudoku_cells(b)
    if ca is None or cb is None:
        return 0.0
    return sum(x == y for x, y in zip(ca, cb)) / 81


def chrf_utility() -> Utility:
    from sacrebleu.metrics import CHRF
    metric = CHRF()  # sacrebleu defaults, as in Phase 1 sentence chrF
    return lambda hyp, ref: metric.sentence_score(hyp, [ref]).score


class CachedUtility:
    """Memoises utility(a, b) over text pairs; pools repeat many texts."""

    def __init__(self, utility: Utility):
        self.utility, self.cache = utility, {}

    def __call__(self, a: str, b: str) -> float:
        key = (a, b)
        if key not in self.cache:
            self.cache[key] = self.utility(a, b)
        return self.cache[key]


def usable(pool: Sequence[dict]) -> list[dict]:
    """Candidates that can be selected, in rank order."""
    rows = [c for c in pool if c.get("generation_error") is None and isinstance(c.get("text"), str)]
    return sorted(rows, key=lambda c: c["candidate_rank"])


def mbr_scores(texts: Sequence[str], utility: Utility) -> list[float]:
    """Mean utility of each text to every other entry (by position; duplicates count)."""
    n = len(texts)
    if n == 1:
        return [0.0]
    return [sum(utility(texts[i], texts[j]) for j in range(n) if j != i) / (n - 1) for i in range(n)]


def _best(rows: Sequence[dict], scores: Sequence[float]) -> tuple[dict, float]:
    i = max(range(len(rows)), key=lambda k: (scores[k], -rows[k]["candidate_rank"]))
    return rows[i], scores[i]


def select_mbr(pool: Sequence[dict], utility: Utility) -> tuple[dict, float] | None:
    rows = usable(pool)
    if not rows:
        return None
    return _best(rows, mbr_scores([r["text"] for r in rows], utility))


def select_mbr_unique(pool: Sequence[dict], utility: Utility) -> tuple[dict, float] | None:
    rows = usable(pool)
    if not rows:
        return None
    first: dict[str, dict] = {}
    for r in rows:  # rank order, so each text keeps its lowest-rank candidate
        first.setdefault(r["text"], r)
    reps = list(first.values())
    return _best(reps, mbr_scores([r["text"] for r in reps], utility))


def select_majority(pool: Sequence[dict], utility: Utility) -> tuple[dict, float] | None:
    rows = usable(pool)
    if not rows:
        return None
    counts = Counter(r["text"] for r in rows)
    top = max(counts.values())
    texts = [r["text"] for r in rows]
    scores = mbr_scores(texts, utility)
    tied = [k for k, r in enumerate(rows) if counts[r["text"]] == top]
    chosen, _ = _best([rows[k] for k in tied], [scores[k] for k in tied])
    return chosen, top / len(rows)


FUNCS = {"S1_majority": select_majority, "S2_mbr": select_mbr, "S3_mbr_unique": select_mbr_unique}


def run_pool(candidates: Sequence[dict], utility: Utility, ks: Sequence[int] = KS) -> list[dict]:
    """Select at each K on the first K candidates (by rank) of every input's nested pool."""
    pools: dict[int, list[dict]] = {}
    for c in candidates:
        pools.setdefault(c["input_id"], []).append(c)
    out = []
    for input_id in sorted(pools):
        pool = sorted(pools[input_id], key=lambda c: c["candidate_rank"])
        for k in ks:
            first_k = [c for c in pool if c["candidate_rank"] < k]
            for name in SELECTORS:
                picked = FUNCS[name](first_k, utility)
                row = {"input_id": input_id, "example_id": pool[0]["example_id"], "k": k,
                       "selector": name, "candidate_id": None, "candidate_rank": None, "score": None}
                if picked is not None:
                    row.update(candidate_id=picked[0]["candidate_id"],
                               candidate_rank=picked[0]["candidate_rank"], score=round(picked[1], 6))
                out.append(row)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", help="pool directory (default runs/<run-id>)")
    p.add_argument("--run-id")
    p.add_argument("--task", choices=("wmt", "sudoku"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ks", default=",".join(map(str, KS)))
    a = p.parse_args(argv)
    run_dir = Path(a.run_dir) if a.run_dir else ROOT / "runs" / a.run_id
    cand_path = run_dir / "candidates.jsonl"
    blob = cand_path.read_bytes()
    candidates = [json.loads(l) for l in blob.decode("utf-8").splitlines() if l.strip()]
    utility = CachedUtility(chrf_utility() if a.task == "wmt" else sudoku_utility)
    ks = tuple(int(k) for k in a.ks.split(","))
    rows = run_pool(candidates, utility, ks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    spec = {"pool": str(run_dir), "candidates_sha256": hashlib.sha256(blob).hexdigest(),
            "selectors_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "task": a.task, "ks": list(ks), "selectors": list(SELECTORS),
            "inputs": len({c["input_id"] for c in candidates}), "rows": len(rows),
            "reads_references": False}
    (out / "selection-spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
