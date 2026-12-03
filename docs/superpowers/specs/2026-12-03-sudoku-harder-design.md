# P1.7 Harder Sudoku on the released Sudoku-hard checkpoint (pre-registration)

Status: pre-registered 2026-12-03, before any generation on these sets.

## Question

The released Sudoku-hard checkpoint solves its own test puzzles (30 clues) well. Does it still solve
puzzles with fewer clues, or from another source? Does K=64 sampling at the frozen settings help
more as puzzles get harder?

## Sets

All sets use the release token format (91 tokens), task `sudoku-hard`, split `test`. Built by
`scripts/prepare_sudoku_extension.py` into `.local/artifacts/phase1-ext/prepared/<set>/`.
Every puzzle was checked to have exactly one solution, equal to its reference.

| Set | Source | Clues | Count |
|---|---|---|---|
| x25 | released hard test puzzles 0-199, clues removed at random (seed 20261203 * 1000 + i) while the solution stays unique | 25 | 172 (28 puzzles could not reach 25 clues; listed in the manifest) |
| ext30 | sapientinc/sudoku-extreme test split, random draw (seed 20261233) | 30-36, mean 33.8 | 200 |
| ext23 | sapientinc/sudoku-extreme test split, random draw (seed 20261226) | 23-27, mean 25.0 | 200 |

Grids that equal a released hard-test solution are excluded (none were found). Sudoku-extreme
parquet sha256 `2a4c2e75…45e7a`. The dataset page gives no licence. We use it for evaluation
only and do not redistribute it.

Note: x25 is paired with the released test (same grids, fewer clues). ext30 checks a source shift
at about the training clue count. ext23 combines both shifts.

## Procedure

1. Greedy baseline for each set (`--k 1 --greedy-baseline`, seed 20261112).
2. For each set with greedy solve rate at or below 95%: K=64 at the frozen Sudoku-hard settings
   (T=2.1, top_k=0, top_p=0.95, seed 20261112).
3. Score with the existing Sudoku verifier. A candidate is correct only if it equals the
   reference grid (the solution is unique, so this is the same as being a valid solution that
   keeps the clues).

## Measures

- Greedy solve rate, with Wilson 95% interval.
- K=64 oracle (any of 64 correct), majority vote, and mean per-candidate solve rate.
- Gain over greedy: oracle minus greedy, with a paired bootstrap interval (10,000 resamples,
  seed 20261203).
- x25 only: paired comparison with the same puzzles at 30 clues (released test run
  `p16-sudoku-hard-test200-k64-v1` and the greedy n200 run).

## Expectations (stated before running)

No numeric prediction. We will report each set as it falls. Results are labelled "verified"
(exact solver check). No API spend.

## Limits

- One checkpoint, one seed.
- x25 drops 28 puzzles that could not be reduced, which may bias it toward easier grids.
- Sudoku-extreme ratings were not used for the draw.
