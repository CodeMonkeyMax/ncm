# Phase 1 Extension: Sudoku Medium and Hard (P1.6) — Design

**Status:** Approved and run, 2026-12-03. Results are in the [Phase 1 report](../../results/phase1-report.md#sudoku-medium-and-hard-p16).

## 1. Why

Phase 1 needs at least one task where extra samples have room to help **and** correctness is exact.

- **XSum** cannot be evaluated semantically under the current question. About 86-90% of its gold summaries contain content unsupported by the article (Maynez et al. 2020 annotations), and both judges reject most references. See the semantic appendix in the Phase 1 report.
- **Sudoku easy** has exact correctness but no headroom. Greedy solves 198/200 puzzles, and 92% of K=64 candidates are duplicates.
- **WMT14** works, but it is the only natural-language task left. It stays.

Sudoku medium and hard use the same checker as easy, with no judge and no API cost, on harder puzzles. If greedy accuracy falls well below 100%, Oracle@K and later selectors can be measured against exact answers. Medium sits between easy and hard, which gives a three-point difficulty curve.

## 2. What was downloaded

Same pinned revisions as the Phase 0 manifest (`configs/phase0/artifacts.json`):

- checkpoints: `hazyresearch/ncm-checkpoints@d342ce8a…`
- puzzle data: `hazyresearch/ncm-datasets@6580ba41…`

Record: `.local/artifacts/sudoku-medium-hard-download.json`.

| File | Size | sha256 prefix |
|---|---:|---|
| `sudoku/medium/generator.pt` | 102,560,203 | `8336b53fa3dc` |
| `sudoku/medium/tokenizer.pt` | 59,816,209 | `aca5523a0c47` |
| `sudoku/medium/config.yaml` | 1,982 | `a399820c7adb` |
| `sudoku/hard/generator.pt` | 102,560,203 | `9e0bfe44abc1` |
| `sudoku/hard/tokenizer.pt` | 59,816,209 | `3bc6aecad8e1` |
| `sudoku/hard/config.yaml` | 1,980 | `8d58c49e6fe5` |
| `sudoku/medium/puzzles.pickle` | 372,063 | `d49cd2b380bd` |
| `sudoku/hard/puzzles.pickle` | 372,063 | `dd7b6763e559` |
| `sudoku/{medium,hard}/solutions.pickle` | 364,063 | `b52de75f5e46` |

**Facts about the data:**

- Each level holds 2,000 puzzles.
- `solutions.pickle` is byte-identical across easy, medium and hard, so all three levels use the same solved grids.
- The levels are nested. Each level removes about five more clues than the one before (exactly 40, 35 and 30 clues; corrected 2026-12-03, an earlier draft gave 52/47/42 from a wrong token count). Puzzle *i* is the same grid at every level, which makes difficulty the only variable.
- The only config difference from easy is training dropout (0.2 versus 0.1). It has no effect at inference.

## 3. Plan

Each step follows the Phase 0/1 procedure already used for easy, with the same scripts, scorer and seed scheme.

1. **Manifest.** Add the ten files above to `configs/phase0/artifacts.json` with full hashes. Run `verify_p0a.py`.
2. **Greedy baseline (P0 procedure).** Run upstream greedy decoding on puzzles 0-199 for each level, with independent rescoring (exact match, validity, clue preservation, cell accuracy). Compare with the paper's reported medium and hard numbers, if it gives any.
3. **Development set (changed from easy).** Use puzzles **1000-1049** from each level's own file. Easy used synthetic 40-clue puzzles because there is no validation split, and that set understated held-out degradation. Puzzles 1000-1049 come from the released distribution and are disjoint from evaluation inputs 0-199. The cost of this choice: they share the test file. We never evaluate on them.
4. **Calibrate sampling (P1.2 procedure).** Run a small grid on the dev set at K=4: temperature × `top_p`, starting around easy's frozen `temperature=2.1, top_k=0, top_p=0.95`. Choose one configuration per level on dev data only, and confirm exact repeatability. Freeze before any held-out stochastic run.
5. **Held-out sweep (P1.3/P1.4).** Run K=64 nested pools on puzzles 0-199 per level, then the same analysis as the Phase 1 report: Oracle@K versus rank 0 and versus greedy, duplicates, bootstrap intervals and compute.
6. **Report.** Add a Phase 1 report section. Call results "verified" (deterministic checker).

## 4. Budget

- **GPU:** easy took 23.5 minutes for 200 × 64 candidates on the RTX 3080. Expect about 25 minutes per level for the sweep plus about 10 minutes for calibration and repeats, so roughly 1-1.5 GPU-hours for both levels.
- **Disk:** about 0.33 GB downloaded. Candidate pools are small.
- **API:** none.

## 5. Decision rules

- **Proceed to the held-out sweep for a level only if** greedy exact accuracy on puzzles 0-199 is at most 95%. Above that, the level has too little headroom, like easy.
- **Report a level as showing candidate-scaling headroom if** Oracle@64 minus greedy has a 95% bootstrap interval excluding zero.
- **Report negative results** in full, including a level where sampling degrades validity more than it helps.

## 5a. Results so far and calibration rule (fixed 2026-12-03, before any dev sampling)

**Greedy baselines (test puzzles 0-199, independently rescored):**

| Level | Solved | Cell accuracy | Decision |
|---|---:|---:|---|
| medium | 195/200 (97.5%) | 99.91% | Above 95%: stop. Report as headroom-limited, like easy. |
| hard | 169/200 (84.5%) | 98.36% | At or below 95%: calibrate and sweep. |

**Development set check:** none of the 50 dev puzzles (1000-1049) or their solution grids appears in test puzzles 0-199.

**Calibration (hard only).** Dev puzzles 1000-1049, seed 20261112, replicate 0, K=4.

1. Run greedy on dev first (`--greedy-baseline`, K=1). Call its exact rate G.
2. Grid: `top_k=0`, `top_p=0.95`, temperature 1.0, 1.5, 2.1 and 2.5.
3. **Default:** temperature 2.1 (easy's frozen setting). This keeps the levels comparable.
4. Switch away from the default only if another configuration solves at least **3 more dev puzzles at Oracle@4**, and it meets both conditions below. The default must meet them too:
   - 0 errors;
   - K=1 (rank 0) exact rate at least G − 10 points.

   On a tie, keep the default; after that, prefer the lower temperature.
5. Repeat the chosen configuration with the same seed. Every candidate text and error field must match exactly. Then freeze it.

Fifty puzzles is a small sample (one puzzle is 2 points). The margin stops noise from picking the configuration.

## 5b. Calibration result and freeze (2026-12-03, before any held-out sampling)

Dev puzzles 1000-1049, seed 20261112, K=4, `top_k=0`, `top_p=0.95`. Scored with `scripts/metrics.py`.

| Run | Errors | Rank-0 exact | Oracle@4 | All candidates exact | Clues kept | Mean unique / puzzle |
|---|---:|---:|---:|---:|---:|---:|
| greedy (K=1) | 0 | 47/50 (G = 94%) | — | 94.0% | 100% | 1.00 |
| T=1.0 | 0 | 45/50 | 48/50 | 87.5% | 98.5% | 1.40 |
| T=1.5 | 0 | 45/50 | 49/50 | 86.5% | 99.5% | 1.48 |
| **T=2.1 (default)** | 0 | 43/50 | 47/50 | 80.5% | 98.5% | 1.70 |
| T=2.5 | 0 | 37/50 | 48/50 | 72.0% | 91.0% | 2.08 |

**Rule outcome.** The floor is G − 10 = 84% (42/50).
- T=2.1 meets the floor (43/50) and has 0 errors.
- No configuration reaches Oracle@4 ≥ 50 (default 47 + 3).
- T=2.5 also fails the floor.

**Frozen:** `temperature=2.1, top_k=0, top_p=0.95`, the same as easy.

**Repeat:** `p16-sudoku-hard-t2p1-repeat-v1` reproduced all 200 candidate texts, seeds and error fields exactly.

**Notes:**
- Dev greedy (94%, 47/50) is higher than test greedy (84.5%). The dev set may be easier, but with 50 puzzles part of the gap may be sampling noise.
- T=1.5 did best on the dev set (49/50) but did not clear the pre-set margin. It is not tested on held-out data.

## 6. Out of scope

Phase 2 selectors, more replicates, K=256 and LM1B size comparisons. LM1B (small/medium/large) is the natural Phase 4 test of "inference compute versus model size" but needs a quality measure. It gets its own proposal.

## 7. Owner decisions (approved 2026-12-03)

1. Approve P1.6 as scoped (Sudoku medium and hard; WMT14 kept; XSum semantic scoring paused pending the human-label calibration test).
2. Approve the development set choice (puzzles 1000-1049 of the released files).
3. Approve the 95% greedy cut-off in §5.
