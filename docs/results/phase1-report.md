# Phase 1 Candidate Sampling Report

**Status:** P1.1-P1.4 are complete for the initial held-out sweep on the RTX 3080. P1.6 (Sudoku medium and hard) is complete. The semantic evaluation (P1.4a) is complete for WMT14:
- the pilot (inputs 0-24, both tasks) is reported in the appendix;
- the full WMT14 stage (inputs 0-199) is reported in [its own section](#semantic-evaluation-wmt14-full-stage-p14a-stage-4-inputs-0-199);
- XSum semantic scoring stays out: the judges failed the pre-registered test against human labels ([P1.4b](#xsum-judges-versus-human-labels-p14b)).

No Phase 2 selector was run.

## Summary and decision

The sampler produced one nested K=64 candidate pool for each of the first 200 official test examples in XSum, WMT14 and Sudoku easy. Each pool contains 12,800 records, for 38,400 total candidates. All three runs completed within the recorded 2.5 GPU-hour budget: 83.0 minutes of end-to-end wall time, including 82.6 minutes of synchronized generation. One XSum candidate returned an empty generation; the sampler retained and recorded it rather than silently resampling.

Reference-scored oracle gains are large for XSum and WMT14, but they describe candidate availability, not a practical selection result. The stochastic first candidate is substantially worse than the greedy baseline on WMT14 and Sudoku. Sudoku reaches 100% reference-oracle success at K=64, but its pool has a 91.8% duplicate fraction and gains only two examples over greedy. An independently approved Phase 2 selector experiment could be justified for XSum first, with WMT14 treated cautiously; Sudoku is a low-priority candidate-scaling target. No Phase 2 work is authorized by this report.

**P1.6 update (2026-12-03):** Sudoku hard (greedy 84.5%) reaches 99.0% at Oracle@64, a gain of +14.5 points over greedy (95% CI 10.0 to 19.5). It is the first exactly-checked task in this project with measured candidate-scaling headroom. Medium greedy solves 97.5% and stops under the pre-set 95% rule. See [Sudoku medium and hard](#sudoku-medium-and-hard-p16).

## Frozen protocol and provenance

- Sampling configurations were selected using only the separate development data documented in the [Phase 0/1 plan](../implementation-phases-0-1.md), then frozen before held-out stochastic generation.
- Evaluation IDs are `0-199` from each task's pinned test split. The P0 greedy outputs and scores on these same prefixes were already available; only the stochastic configs were held back, selected on development data, and frozen before these pools were generated. The archived greedy outputs are paired baselines, and stochastic references are read after each generation run completes.
- Seed schedule: base seed `20261112`, replicate `0`, candidate seed derived from `(base seed, task, input ID, replicate, candidate rank)`. Candidate ranks 0-63 are one saved stream; K=1, 4 and 16 results are prefixes of K=64.
- References were not included in the source-only input JSONL. Dataset manifests record hashes and the P0 baseline source run. All candidate pools, manifests and offline score JSON are under ignored `runs/`.

| Task | Frozen sampling settings | Candidate run | Candidate count / errors | Generator SHA-256 prefix | Input SHA-256 prefix | Candidate SHA-256 prefix |
|---|---|---|---:|---|---|---|
| XSum | `temperature=0.7`, `top_k=100`, `top_p=0.95`; upstream penalties unchanged | `p13-xsum-test200-k64-v1` | 12,800 / 1 | `f152f390253d` | `8c9743739237` | `827976c0265a` |
| WMT14 | `temperature=0.7`, `top_k=100`, `top_p=0.95` | `p13-wmt14-test200-k64-v1` | 12,800 / 0 | `ae580cbbb400` | `e1a58256f90b` | `7c4c20eff598` |
| Sudoku easy | `temperature=2.1`, `top_k=0`, `top_p=0.95` | `p13-sudoku-easy-test200-k64-v1` | 12,800 / 0 | `1cefebcd1eae` | `e4fe478642ba` | `4275d47ca672` |

The model config hashes are `6f10a7f8b97a` (XSum), `6469ffcfcda5` (WMT14), and `3b419835923b` (Sudoku). The sampler adapter hash is `0381429bcf62` for all three pools. Full hashes and complete per-run provenance are in each run's `manifest.json` and `generation-checkpoint.json`.

The selected development configurations were each rerun over the same 50 inputs and seed. Candidate text and error fields matched exactly across the original and repeat runs for all three tasks.

## K=1 comparison with greedy

| Task | Metric | Greedy baseline | Stochastic K=1 | Paired K=1 minus greedy |
|---|---|---:|---:|---:|
| XSum | ROUGE-1 F (%) | 34.061 | 33.422 | -0.639 |
| XSum | ROUGE-2 F (%) | 12.443 | 11.662 | -0.781 |
| XSum | ROUGE-L F (%) | 27.475 | 26.897 | -0.579 |
| WMT14 | Corpus BLEU | 18.668 | 15.254 | -3.414 |
| WMT14 | Lowercase corpus BLEU | 19.449 | 16.020 | -3.428 |
| WMT14 | Corpus chrF | 46.177 | 43.766 | -2.411 |
| Sudoku easy | Exact and valid solution rate | 99.0% | 88.0% | -11.0 points |

XSum K=1's paired 95% bootstrap intervals versus greedy include zero for all three ROUGE measures. WMT14's sentence-level chrF difference is -2.112 points (95% paired bootstrap CI: -3.605 to -0.593); its corpus BLEU comparison is reported above. The Sudoku K=1 exact/valid difference is -11 points (95% CI: -15.5 to -7.0 points). Mean output length was 20.57 words for XSum K=1 versus 20.97 greedy, and 17.90 versus 17.47 for WMT14; WMT14's K=1 length ratio was 0.9112 versus 0.8893 greedy.

## Quality-versus-K curves

All confidence intervals are paired bootstrap intervals over the 200 input examples (5,000 resamples, seed `20261112`). Candidate outputs within a prompt are not treated as independent examples. Oracle scores choose the best candidate independently per metric using held-out references; this is an offline upper bound, not a deployable selector.

### XSum

ROUGE values are mean per-example F-measures in percent. Gains are ROUGE-L points.

| K | Mean sampled ROUGE-L | Oracle@K ROUGE-L | Oracle gain vs. rank 0 (95% CI) | Oracle gain vs. greedy (95% CI) | Prompts beating greedy |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.897 | 26.897 | 0.000 | -0.579 (-1.943, 0.790) | 43.0% |
| 4 | 26.989 | 33.741 | 6.844 (5.893, 7.806) | 6.265 (5.158, 7.427) | 78.0% |
| 16 | 27.033 | 38.696 | 11.799 (10.642, 12.971) | 11.221 (10.058, 12.396) | 95.0% |
| 64 | 26.793 | 42.816 | 15.920 (14.708, 17.203) | 15.341 (14.194, 16.521) | 97.5% |

At K=64, Oracle@K ROUGE-1/2/L is 49.901 / 26.826 / 42.816; mean sampled ROUGE-1/2/L is 33.418 / 11.868 / 26.793. The reference-ROUGE oracle does not establish factuality.

### WMT14

Oracle ranking uses sentence-level chrF, not corpus BLEU. The K=1 row also reports corpus metrics above; sentence-level chrF gains below must not be interpreted as corpus BLEU gains.

| K | Mean sampled sentence chrF | Oracle@K sentence chrF | Oracle gain vs. rank 0 (95% CI) | Oracle gain vs. greedy (95% CI) | Prompts beating greedy |
|---:|---:|---:|---:|---:|---:|
| 1 | 43.862 | 43.862 | 0.000 | -2.112 (-3.605, -0.593) | 41.5% |
| 4 | 44.359 | 51.309 | 7.447 (6.313, 8.652) | 5.335 (4.120, 6.594) | 73.0% |
| 16 | 44.673 | 56.208 | 12.346 (11.068, 13.708) | 10.234 (9.046, 11.476) | 90.0% |
| 64 | 44.512 | 59.870 | 16.008 (14.597, 17.505) | 13.896 (12.525, 15.291) | 96.0% |

At K=64, 775 of 12,800 translations are duplicates (6.05%). The K=1 corpus BLEU loss makes the low-K operating point a concern even though reference-ranked sentence chrF shows substantial candidate availability.

### Sudoku easy

Rates are fractions of examples; gains are percentage points. The held-out greedy baseline solves 198/200 examples exactly.

| K | Mean sampled exact rate | Oracle@K exact rate | Oracle gain vs. rank 0 (95% CI) | Oracle gain vs. greedy (95% CI) | Prompts beating greedy |
|---:|---:|---:|---:|---:|---:|
| 1 | 88.0% | 88.0% | 0.0 | -11.0 (-15.5, -7.0) points | 0.0% |
| 4 | 90.0% | 99.0% | 11.0 (7.0, 15.5) points | 0.0 (0.0, 0.0) points | 0.0% |
| 16 | 91.2% | 99.5% | 11.5 (7.0, 16.0) points | 0.5 (0.0, 1.5) points | 0.5% |
| 64 | 91.0% | 100.0% | 12.0 (8.0, 16.5) points | 1.0 (0.0, 2.5) points | 1.0% |

The stochastic K=1 clue-preservation rate is 92.0%; at K=64, mean sampled exact/valid rate is 91.0% and mean clue preservation is 95.3%. Oracle@64 repairs the two greedy misses, but this reference-based result does not show that an available selector can find those candidates.

## Diversity, duplicates and generation failures

| Task | K | Prompts with ≥2 unique candidates | Mean unique candidates per prompt | Duplicate fraction |
|---|---:|---:|---:|---:|
| XSum | 4 | 200/200 | 4.00 | 0.13% |
| XSum | 16 | 200/200 | 16.00 | 0.03% |
| XSum | 64 | 200/200 | 63.93 | 0.11% |
| WMT14 | 4 | 199/200 | 3.94 | 1.50% |
| WMT14 | 16 | 200/200 | 15.41 | 3.69% |
| WMT14 | 64 | 200/200 | 60.12 | 6.05% |
| Sudoku easy | 4 | 65/200 | 1.38 | 65.63% |
| Sudoku easy | 16 | 139/200 | 2.24 | 86.00% |
| Sudoku easy | 64 | 194/200 | 5.23 | 91.83% |

The only generation failure was `xsum:test:53`, candidate rank 9: the model emitted an empty string. It is explicitly recorded, contributes zero lexical score, and remains in K≥16 pools. No candidate was silently discarded or resampled.

## Example-level audit

These are reference-scored diagnostics only; no candidate was deployed or selected.

- **XSum helps:** `xsum:test:88` has greedy ROUGE-L 41.18, stochastic rank 0 at 28.57, and a rank-10 candidate at 86.67. **XSum stalls after rank 0:** `xsum:test:105` is already at 83.33 ROUGE-L for rank 0 and no candidate in the 64-pool scores higher.
- **WMT14 helps by sentence chrF:** `wmt14:test:141` moves from greedy 17.84 and rank 0 at 30.64 to 66.00 at rank 63. **WMT14 stalls after rank 0:** `wmt14:test:74` has 93.22 sentence chrF at rank 0, already above greedy's 66.05, with no higher-scoring candidate in the pool.
- **Sudoku recovers greedy misses:** `sudoku-easy:test:39` and `sudoku-easy:test:106` are greedy failures; exact solutions first appear at ranks 56 and 11. Conversely, `sudoku-easy:test:7` is a greedy success but stochastic rank 0 is incorrect (rank 1 is exact). The 64-pool contains an exact solution for all 200 inputs.

## Compute, uncertainty and limitations

| Task | End-to-end wall time | Synchronized generation | Model load | Remaining run overhead | Offline analysis/scoring |
|---|---:|---:|---:|---:|---:|
| XSum | 29.38 min | 29.23 min | 5.52 s | 3.80 s | 13.52 s |
| WMT14 | 30.15 min | 29.96 min | 6.25 s | 4.86 s | 5.39 s |
| Sudoku easy | 23.51 min | 23.38 min | 2.90 s | 4.71 s | 7.58 s |
| **Total** | **83.04 min** | **82.57 min** | **14.67 s** | **13.37 s** | **26.49 s** |

“Remaining run overhead” is wall time minus synchronized generation and model loading; it includes setup and output serialization, not a disk-only measurement. Offline analysis time includes validation, scoring, bootstrapping and diversity calculations. All pools fit and completed on the 10 GB RTX 3080; no per-process peak VRAM series was recorded.

There was one stochastic replicate. Bootstrap intervals quantify input-sample uncertainty for these fixed pools, not seed-to-seed variation. XSum's requested manual factuality audit was not performed, and Jev/semantic API scoring remains separately gated; lexical ROUGE must not be described as a factuality result. WMT14 oracle ranking is sentence-level chrF. Sudoku's synthetic 40-clue development set understated the held-out K=1 degradation and is not representative evidence for the released test set.

K=256, extra replicates, semantic scoring, and a Phase 2 selector were not run. The available results justify proposing a separately approved Phase 2 selection study, prioritizing XSum and treating WMT14's lower K=1 BLEU as a constraint. Sudoku offers little measured incremental headroom over greedy at the current budget.

## Sudoku medium and hard (P1.6)

Design and the rules set in advance: [P1.6 design](../superpowers/specs/2026-12-03-sudoku-medium-hard-design.md). Checkpoints and puzzles come from the same pinned Hugging Face revisions as easy. The three levels share solution grids, and puzzle *i* is the same grid at every level, so difficulty is the only thing that changes. Results are **verified** by the deterministic Sudoku checker. No judge or API was used.

**Greedy baselines, test puzzles 0-199.** Each was independently rescored, and the rescores matched the upstream scores exactly.

| Level | Exact and valid | Cell accuracy | Run | Decision (sweep only if ≤ 95%) |
|---|---:|---:|---|---|
| easy | 198/200 (99.0%) | — | `p05-sudoku-n200-rtx3080-v1` | (swept earlier) |
| medium | 195/200 (97.5%) | 99.91% | `p16-sudoku-medium-greedy-n200-v1` | stop: headroom-limited |
| hard | 169/200 (84.5%) | 98.36% | `p16-sudoku-hard-greedy-n200-v1` | sweep |

**Development set and calibration (hard).**
- Released puzzles 1000-1049. None of the puzzles or their solution grids appears in test puzzles 0-199.
- A rule fixed before sampling kept easy's setting: `temperature=2.1, top_k=0, top_p=0.95`. No alternative solved the required 3 extra dev puzzles at Oracle@4.
- An exact repeat reproduced all 200 dev candidates.
- Dev greedy solves 94% (47/50), against 84.5% on test. The dev set may be easier, but with 50 puzzles part of the gap may be sampling noise.

**Held-out K=64 sweep, hard** (`p16-sudoku-hard-test200-k64-v1`).
- 12,800 candidates, 0 errors.
- 27.0 minutes of generation (0.126 s per candidate).
- Paired bootstrap over input IDs: 5,000 resamples, seed 20261112.

| K | Mean sampled exact rate | Oracle@K exact rate | Oracle gain vs. rank 0 (95% CI) | Oracle gain vs. greedy (95% CI) | Prompts beating greedy |
|---:|---:|---:|---:|---:|---:|
| 1 | 78.0% | 78.0% | 0.0 | -6.5 (-12.0, -1.5) points | 4.0% |
| 4 | 78.6% | 92.0% | 14.0 (9.5, 19.0) points | 7.5 (3.0, 12.0) points | 9.0% |
| 16 | 78.7% | 96.5% | 18.5 (13.5, 24.0) points | 12.0 (8.0, 16.5) points | 12.0% |
| 64 | 78.7% | **99.0%** | 21.0 (15.5, 26.5) points | **14.5 (10.0, 19.5) points** | 14.5% |

**Findings**
- **Headroom is shown.** The interval for Oracle@64 minus greedy excludes zero, so hard meets the pre-set headroom rule. Easy did not (+1.0, CI 0.0 to 2.5).
- **Coverage.** Among the 31 puzzles greedy fails, 29 have at least one exact solution in the pool. No puzzle that greedy solves is lost.
- **Where the correct candidates are.** In the 29 rescued pools, the number of exact candidates out of 64 ranges from 1 to 57, with a median of 15. Several rescued pools hold only 1 or 2 exact candidates.
- **A single sample is worse than greedy.** The first stochastic candidate is 6.5 points below greedy. The mean clue preservation of sampled candidates is 95.9% at K=64.
- **Duplicates.** At K=64, 81.8% of candidates are duplicates, with a mean of 11.65 unique grids per puzzle. Easy had 91.8% duplicates.
- **A reference-free selector works here (post-hoc check, not pre-registered).** These are reference-oracle results. For Sudoku, though, a checker that does not use the reference can rule out any grid that breaks a row, column or box rule or changes a clue. All 200 test puzzles have exactly one solution, so any grid that passes this check is the correct one.
  - At K=64, 4 candidates are valid grids that change a clue. The rule rejects them.
  - No candidate is a valid, clue-keeping grid that is not the solution.
  - The rule "pick any valid grid that keeps the clues" finds a correct grid in 198/200 pools, the same as the oracle.
  - To reproduce: `scripts/check_sudoku_selector.py`, which writes `selector-check.json` in the run directory.

  This is a property of exactly-checkable puzzles. It is not evidence for natural-language tasks, where no such checker exists. A Phase 2 proposal should treat it as a sanity baseline, not a selector result.

## Semantic evaluation: WMT14 full stage (P1.4a stage 4, inputs 0-199)

**Status:** Complete, 2026-12-03. Same frozen protocol as the pilot (`protocol_hash` `767ff5895192…`, thresholds (0.8, 0.2)), same judges, same labels. Analysis: `runs/p14-semantic-analysis-full-v1/semantic-analysis.json`, 5,000 input-level bootstrap resamples, seed `20261112`. XSum was not scored at this stage (see the [XSum limitation](#xsum-task-validity-limitation)).

### Pass-within-K

Share of the 200 input pools with at least one pass among the first K candidates, with 95% intervals. The lexical oracle is best-of-first-K sentence chrF.

| K | Lexical oracle | Jev-scored | Judge-resolved | Reference-equivalent | Pools with an uncertain item |
|---:|---:|---:|---:|---:|---:|
| 1 | 43.86 | 0.035 (0.010-0.060) | 0.135 (0.090-0.185) | 0.060 (0.030-0.095) | 0.265 |
| 4 | 51.31 | 0.125 (0.080-0.170) | 0.310 (0.245-0.375) | 0.170 (0.120-0.220) | 0.510 |
| 16 | 56.21 | 0.250 (0.195-0.310) | 0.515 (0.445-0.585) | 0.355 (0.290-0.420) | 0.745 |
| 64 | 59.87 | 0.390 (0.320-0.460) | 0.605 (0.535-0.670) | 0.475 (0.405-0.545) | 0.855 |

- **Jev decisions** over 12,800 candidates: 674 pass, 9,247 fail, 2,879 uncertain, 0 errors, 0 missing.
- **The lexical-oracle column was checked independently.** Rescoring the raw candidate and reference files directly with `sacrebleu` reproduced every value exactly (43.862, 51.309, 56.208, 59.870). These also equal the [WMT14 table](#wmt14) above.
- **The full-stage records reproduce the pilot.** Restricted to inputs 0-24, they give every pilot value in the four curves exactly (`runs/p14-semantic-analysis-full-check-0to24`). So pruning and reusing pilot results changed nothing on the pilot inputs.
- **Judge-resolved items were pruned.** The second judge scored only the Jev-uncertain items ranked before their pool's first confident Jev pass: 1,486 of 2,879. A later item cannot change any pass-within-K value, because the pool already passes from that rank on (commit `62f7cfc`; a test confirms the curves are unchanged). Of the 1,486: 355 pass, 1,107 fail, 24 uncertain, 0 errors.
- **Reading the curves.** Semantic pass-within-K rises steadily with K. At K=64, 39% of pools contain a candidate Jev alone accepts, and 61% when the second judge resolves Jev's uncertain items. Most pools (86%) still hold at least one item that neither judge resolved. Uncertain items count as not-pass, so these curves are lower bounds under the protocol.
- **Pilot comparison.** The pilot (inputs 0-24) gave 0.28 (0.12-0.48) Jev-scored and 0.40 (0.20-0.60) judge-resolved at K=64. The full-stage Jev-scored value (0.39) is inside the pilot interval. The judge-resolved value (0.605) is just above it, so the first 25 inputs were somewhat harder than the 200 as a whole.

### Judge error

**Audit of confident Jev verdicts.** A stratified sample of 100 confident verdicts (seed `20261203`: 50 low-lexical passes, 25 other passes, 25 fails) went to the second judge. It disagreed on 1, in the low-lexical-pass stratum, with 0 errors and 0 uncertain. Reweighted by stratum size (138 low-lexical passes out of 9,921 confident verdicts), the disagreement rate is 0.03%.

**Owner review (owner-reviewed).** The owner reviewed the one disagreement blind:

- `wmt14:test:81:candidate:33` (Jev pass, second judge fail): owner verdict **can't tell**. The owner's note: "the people" and "they" do not mean quite the same thing, but the candidate is not clearly wrong.

A "can't tell" verdict supports neither judge, so the adjusted confident-error estimate is not available for this stage. The pilot estimate (2.0% per judge, n=2) remains the only one.

### Threshold sensitivity

Jev-scored pass-within-K at K=64 when one threshold moves one grid step:

| (high, low) | K=64 | Pools with uncertain |
|---|---:|---:|
| (0.8, 0.2) frozen | 0.390 | 0.855 |
| (0.7, 0.2) | 0.450 | 0.820 |
| (0.9, 0.2) | 0.300 | 0.890 |
| (0.8, 0.1) | 0.255 | 0.910 |
| (0.8, 0.3) | 0.435 | 0.795 |

A one-step change moves the K=64 value by up to 0.135. The shape of the curve does not change: it rises with K at every neighbour.

### Spend

| Stage | Judge | Requests | Cost (USD) |
|---|---|---:|---:|
| All 12,800 candidates | Jev | 12,025 (+775 duplicate texts reused) | 0.37 |
| Uncertain resolution | second | 1,316 new (+170 reused from the pilot) | 8.98 |
| Audit | second | 100 | 0.51 |
| **Stage 4, new spend** | | | **9.87** |

The owner approved a $15 cap for stage 4. The analysis file lists the uncertain stage at $10.46 because it includes the $1.48 pilot batch whose results were reused; that $1.48 was billed once, in the pilot. Project API spend to date: $5.01 (pilot) + $9.87 = **$14.88**.

### Decision

WMT14 judging at full scale agrees with the pilot. Calibrated false passes are near zero, the audited disagreement rate is small, and semantic pass-within-K grows with K. For a Phase 2 selector on WMT14, the realistic target is between the Jev-scored and judge-resolved curves: about 0.39 to 0.61 of pools at K=64, against about 0.04 to 0.14 for a single sample. A large uncertain share remains, so a selector that relies on Jev alone will miss many acceptable candidates.

## Harder Sudoku on the Sudoku-hard checkpoint (P1.7)

Pre-registration: `docs/superpowers/specs/2026-12-03-sudoku-harder-design.md`. Sets are built by `scripts/prepare_sudoku_extension.py`; each puzzle has exactly one solution. Results are **verified**: a candidate counts only if it equals the unique solution. No API spend.

| Set | What changes | n | Greedy | K=64 oracle | Majority of 64 |
|---|---|---|---|---|---|
| ext30: Sudoku-extreme, 30-36 clues | source only | 200 | 98.5% (95.7-99.5) | not run (greedy > 95%) | - |
| x25: released puzzles thinned to 25 clues | clues only | 172 | 43.0% (35.9-50.5) | 85.5% | 72.1% |
| ext23: Sudoku-extreme, 23-27 clues | source and clues | 200 | 9.5% (6.2-14.4) | 19.0% | 16.5% |

Greedy intervals are Wilson 95%.

**Gain over greedy, with a paired bootstrap 95% interval (10,000 resamples):**

| Set | K=4 | K=16 | K=64 |
|---|---|---|---|
| x25 | +12.2 [+5.2, +19.2] | +27.9 [+20.9, +34.9] | +42.4 [+34.9, +50.0] |
| ext23 | +1.0 [-1.5, +4.0] | +5.5 [+2.5, +9.0] | +9.5 [+5.5, +13.5] |

A single sample at T=2.1 is worse than greedy: 35.5% on x25 and 4.5% on ext23.

**Same grids, 30 clues versus 25 clues (x25's 172 puzzles; 30-clue pool `p16-sudoku-hard-test200-k64-v1`):**

| Clues | K=1 | K=4 | K=16 | K=64 |
|---|---|---|---|---|
| 30 | 80.2% | 93.6% | 97.7% | 99.4% |
| 25 | 35.5% | 55.2% | 70.9% | 85.5% |

### Findings

- **A new source does not hurt.** At the training clue count the model solves 98.5% of Sudoku-extreme puzzles greedily.
- **Fewer clues hurt sharply.** Removing 5 clues from the same grids cuts greedy from about 84% to 43%.
- **Sampling recovers much of the loss.** On x25, the oracle at K=64 reaches 85.5%. Majority vote, which needs no verifier, reaches 72.1%. This is the largest pass-within-K gain in Phase 1 (+42 points).
- **Far below the training range, sampling helps little.** At 23-27 clues, K=64 only doubles a low rate (9.5% to 19%).
- Candidate diversity rises with difficulty: at K=64 a pool has 38 distinct grids on x25 and 59 on ext23.

### Limits

- One checkpoint and one sampling seed.
- x25 drops 28 grids that could not be thinned to 25 clues with one solution; this may favour easier grids.
- The Sudoku-extreme licence is not stated; we use it for evaluation only and do not redistribute it.

## WMT de-en across years and a human check (P1.8)

**Status:** Complete, 2026-12-03. Pre-registration: `docs/superpowers/specs/2026-12-03-wmt-years-design.md`. Same checkpoint, sampling settings (T=0.7, top_k 100, top_p 0.95, seed `20261112`), frozen semantic protocol and thresholds (0.8, 0.2) as WMT14 stage 4. Each year uses the first 200 de-en pairs of newstest2015-2019 (`scripts/prepare_wmt_extension.py`). Labels are the same as stage 4: **Jev-scored** and **judge-resolved**.

### Lexical results

| Year | Greedy BLEU | Greedy chrF | Oracle chrF K=1 | K=4 | K=16 | K=64 |
|---|---:|---:|---:|---:|---:|---:|
| 2014 (stage 4) | 18.67 | 46.18 | 43.86 | 51.31 | 56.21 | 59.87 |
| 2015 | 23.11 | 51.85 | 47.5 | 53.8 | 58.0 | 61.2 |
| 2016 | 28.83 | 54.32 | 52.3 | 58.5 | 63.8 | 67.0 |
| 2017 | 25.10 | 51.93 | 49.6 | 56.1 | 60.1 | 64.2 |
| 2018 | 28.18 | 54.79 | 50.5 | 58.5 | 63.4 | 66.8 |
| 2019 | 25.87 | 50.95 | 47.7 | 55.6 | 61.2 | 64.8 |

Oracle chrF is best-of-first-K sentence chrF. As on WMT14, a single sample at T=0.7 scores below greedy, and the oracle passes greedy by K=4 in every year.

### Semantic pass-within-K

Share of the 200 pools with at least one pass among the first K candidates. Intervals at K=64 are 95% input-level bootstrap (5,000 resamples, seed `20261112`).

| Year | Curve | K=1 | K=4 | K=16 | K=64 |
|---|---|---:|---:|---:|---:|
| 2014 (stage 4) | Jev-scored | 0.035 | 0.125 | 0.250 | 0.390 (0.320-0.460) |
| | judge-resolved | 0.135 | 0.310 | 0.515 | 0.605 (0.535-0.670) |
| 2015 | Jev-scored | 0.045 | 0.110 | 0.220 | 0.300 (0.235-0.365) |
| | judge-resolved | 0.100 | 0.185 | 0.350 | 0.510 (0.440-0.580) |
| 2016 | Jev-scored | 0.065 | 0.120 | 0.220 | 0.315 (0.250-0.380) |
| | judge-resolved | 0.140 | 0.245 | 0.390 | 0.505 (0.435-0.575) |
| 2017 | Jev-scored | 0.070 | 0.165 | 0.330 | 0.440 (0.370-0.510) |
| | judge-resolved | 0.160 | 0.345 | 0.490 | 0.630 (0.565-0.695) |
| 2018 | Jev-scored | 0.060 | 0.125 | 0.215 | 0.330 (0.265-0.395) |
| | judge-resolved | 0.115 | 0.240 | 0.355 | 0.490 (0.420-0.560) |
| 2019 | Jev-scored | 0.050 | 0.110 | 0.200 | 0.295 (0.235-0.360) |
| | judge-resolved | 0.085 | 0.230 | 0.340 | 0.480 (0.415-0.550) |
| **2015-2019 pooled (n=1,000)** | Jev-scored | 0.058 | 0.126 | 0.237 | 0.336 (0.307-0.365) |
| | judge-resolved | 0.120 | 0.249 | 0.385 | 0.523 (0.490-0.554) |

**Second-judge rule.** For each year, the pre-registered rule compared the Jev-scored rate at K=64 with an upper bound that counts every pool with a pruned uncertain item as a pass (`scripts/wmt_years_bounds.py`). The gap was 42-47 points in every year, far above the 2-point threshold, so all five years went to the second judge. As in stage 4, it scored only Jev-uncertain items ranked before their pool's first confident Jev pass:

| Year | Items sent | Pass | Fail | Uncertain | Errors |
|---|---:|---:|---:|---:|---:|
| 2015 | 1,299 | 225 | 1,031 | 43 | 0 |
| 2016 | 1,196 | 389 | 784 | 23 | 0 |
| 2017 | 1,529 | 443 | 1,041 | 45 | 0 |
| 2018 | 1,159 | 240 | 856 | 63 | 0 |
| 2019 | 1,042 | 247 | 778 | 17 | 0 |

**Audit of confident Jev verdicts.** 20 confident verdicts per year (10 low-lexical passes, 5 other passes, 5 fails; seed `20261203`; `scripts/audit_sample.py --sizes 10,5,5`) went to the second judge. It disagreed on 1 of 100: a 2016 low-lexical pass that the second judge failed. Reweighted by stratum size, the disagreement rate is 0.07% for 2016 and 0% for the other years, with 0 errors and 0 uncertain. This is far below the 5% trigger, so there is no owner review.

### Human check: judges versus WMT Direct Assessment

400 de-en system outputs from the newstest2017-2019 DA data (RicardoRei/wmt-da-human-evaluation, Apache-2.0): news domain, at least 2 annotators, 100 per DA z-score quartile, seed `20261203` (`scripts/wmt_da_eval.py`, `runs/p14-wmt-da-v1/analysis.json`). These are MT system outputs, not NCM candidates.

- Jev `p_equivalent` against DA z: Spearman 0.517, Kendall tau-b 0.365. AUC for the top versus the bottom DA quartile: 0.859.

| DA quartile (mean z) | Jev pass rate (95% CI) | Jev uncertain | Second-judge pass rate (95% CI) |
|---|---:|---:|---:|
| Q1 (-1.06) | 0.10 (0.06-0.17) | 37 | 0.25 (0.18-0.34) |
| Q2 (-0.11) | 0.17 (0.11-0.26) | 53 | 0.46 (0.37-0.56) |
| Q3 (0.38) | 0.30 (0.22-0.40) | 51 | 0.58 (0.48-0.67) |
| Q4 (0.85) | 0.61 (0.51-0.70) | 32 | 0.84 (0.76-0.90) |

- Both judges' pass rates rise steadily with human quality. Where Jev was confident (226 of 400), the second judge agreed on 225.
- Neither judge is a stand-in for DA. A quarter of the worst-rated quartile still passes the second judge, and 16% of the best-rated quartile fails it. DA rates overall adequacy on a continuous scale, while the judges ask a strict question: does the output keep the source meaning with no material error?

### Findings

- **WMT14 is not unusual.** The 2015-2019 lexical curves have the same shape, and the pooled judge-resolved rate at K=64 (0.52) is close to WMT14's 0.61. Only 2017 is not below it.
- **Sampling helps semantically in every year.** Judge-resolved pass-within-K rises from about 0.12 at K=1 to 0.52 at K=64 (pooled). Jev alone finds about two thirds of these passes.
- **The judges track human judgement.** The pass rates rise monotonically across the DA quartiles, so the pass-within-K curves measure real quality, not only judge preference.

### Spend

| Item | Judge | Cost (USD) |
|---|---|---:|
| Jev, 5 x 12,800 candidates | Jev | 1.85 |
| Uncertain resolution, 2015-2019 | second | 42.14 |
| DA check, 400 items | Jev + second | 2.38 |
| Audit, 100 items | second | 0.51 |
| **P1.8 total** | | **$46.88** |

The owner approved a $60 cap for P1.8. The runner refused the first 2018/2019 attempt because each year's worst case was above its $14 cap; nothing was spent. The rerun capped each year so that the worst case still fitted in the $60 total. Project API spend to date: $17.09 + P1.8 = **$63.97**.

## XSum judges versus human labels (P1.4b)

**Status:** Complete, 2026-12-03. Pre-registered in the [P1.4b design](../superpowers/specs/2026-12-03-xsum-human-labels-design.md) (commit `1cbd1ca`) before any judge call. Outputs: `runs/p14-xsum-human-v1/` (`analysis.json`, `posthoc-no-reference.json`).

**Data.** Maynez et al. (2020) hallucination annotations: 492 XSum test articles (8 in inputs 0-199 excluded) × 5 summaries (Gold and 4 systems) = 2,460 summaries, 3 crowd workers each. A summary is **faithful** if a majority of workers marked no hallucinated span: 251 faithful (10.2%), 2,209 hallucinated. The judges saw the 512-token article prefix the NCM model reads, with the frozen protocol unchanged.

### Result: XSum stays out of semantic scoring

Jev `material_error` at the frozen thresholds, against the majority human label:

| Measure | Result (95% CI) | Pre-registered limit | Met |
|---|---:|---:|---|
| False-pass rate (hallucinated called clean) | 4.3% (3.6-5.3) | <= 2% | No |
| False-fail rate (faithful called error) | 51.4% (45.2-57.5) | <= 20% | No |

Other measures: uncertain share 12.8%, kappa 0.26 on confident decisions, AUC 0.78. The unanimous-label rule gives the same picture (false-pass 4.7%, false-fail 47.3%). The full pass decision, which adds `task_valid`, is similar (false-pass 4.0%, false-fail 55.4%).

### Where the errors come from

Jev `material_error` by system, majority label:

| System | Faithful n | False-fail | Hallucinated n | False-pass |
|---|---:|---:|---:|---:|
| Gold | 67 | 4.5% | 425 | 21.9% |
| BERTS2S | 60 | 45.0% | 432 | 0.5% |
| PtGen | 52 | 84.6% | 440 | 0.0% |
| TConvS2S | 34 | 73.5% | 458 | 0.2% |
| TranS2S | 38 | 78.9% | 454 | 0.0% |

The judge accepts Gold summaries regardless of the human label, and rejects system summaries regardless of the human label.

**Post-hoc check: the reference causes the false passes (not pre-registered).** A Gold candidate is identical to `reference`. Rerunning Jev with `reference` left blank:
- overall false-pass falls from 4.3% to **0.9%**;
- Gold false-pass falls from 21.9% to 3.5%;
- Gold false-fail rises from 4.5% to 14.9%;
- overall false-fail is unchanged at **52.2%**.

So most false passes come from the judge trusting text that matches the reference. A reference-free question would likely meet the 2% false-pass gate, but this is one post-hoc run and is not evidence for a protocol change by itself.

**The false fails are not caused by the reference.** Both judges fail most system summaries that humans call faithful, with or without a reference:
- In the second-judge sample (28 per system and label, faithful summaries oversampled), the second judge's false-fail rate is 14% on Gold and **71-93%** on the four systems.
- Its overall false-fail is 72.1% and false-pass is 7.1%, so it is no better than Jev.

Two independent judges agree with each other here and disagree with the annotators.

**Full-article check: truncation does not explain the false fails (approved after the main run).** The annotators read the whole article; the judges read 512 tokens. To test this, Jev scored all 2,460 summaries again with the full article as `source`. The articles came from `EdinburghNLP/xsum` (test parquet, sha256 `224e9dbc…`), matched by BBC id; summaries and article starts were checked against the pinned split (`full-report.json`).

| Jev `material_error`, majority label | False-fail | False-pass |
|---|---:|---:|
| 512-token prefix (main run) | 51.4% (45.2-57.5) | 4.3% (3.6-5.3) |
| Full article | 52.6% (46.4-58.7) | 4.8% (4.0-5.8) |
| Prefix, only the 330 articles that fit inside it | 48.3% (40.3-56.3) | 3.4% (2.6-4.4) |

- Only 162 of the 492 articles are longer than the prefix. For the other 330, the judges already saw the whole article, and the false-fail rate is still 48%.
- Giving Jev the full article changes no system's false-fail rate by more than 4 points.

So the false fails come from the judges or from the annotators, not from truncation:
- **Judge too strict:** both judges may reject paraphrase or mild inference in system summaries that humans accept.
- **Annotators too lenient:** the crowd workers may have missed unsupported content in fluent system summaries.

This data cannot separate the two. A small blind owner review of human-faithful system summaries that Jev rejects would.

**Casing check.** Lowercased Gold, as annotated, is judged slightly more leniently than the cased original (mean `p_material_error` +0.028 when cased; 49 of 492 three-way decisions change). All systems were judged in lowercase, so this does not affect comparisons between systems.

### Spend

| Run | Judge | Items | Cost (USD) |
|---|---|---:|---:|
| All summaries | Jev | 2,460 | 0.11 |
| Cased Gold check | Jev | 492 | 0.02 |
| Blank-reference check (post hoc) | Jev | 2,460 | 0.11 |
| Stratified sample | second | 280 | 1.84 |
| Full-article check | Jev | 2,460 | 0.13 |
| **Total** | | | **2.21**, under the $5 cap |

Project API spend to date: $14.88 + $2.21 = **$17.09**.

### Decision

Under the pre-registered rule, XSum stays out of semantic scoring, and the Phase 1 XSum semantic curves remain uninterpretable. For Phase 2, an XSum selector cannot be scored with these judges. A reference-free judge question fixes the false passes in this data but not the false fails. The full-article run rules out truncation as the cause of the false fails; they come from judge strictness or annotator leniency.

## CNN/DM judges versus human labels (FRANK)

**Status:** Complete, 2026-12-03. Pre-registration: `docs/superpowers/specs/2026-12-03-cnndm-judge-check-design.md`. Approved $8 cap; spent **$2.59**. Same frozen judges and thresholds (0.8, 0.2), with summarization wording. Analysis: `runs/p14-cnndm-human-v1/analysis.json`.

**Data:**
- 1,250 CNN/DM system summaries over 250 articles, from FRANK (MIT). Five systems: bart, bert_sum, bus, pgn, s2s. Three annotators label each sentence.
- **Label:** a summary is faithful unless a sentence has a majority error. By that rule, 698 are faithful and 552 contain an error.
- **Source:** the judge sees the full article, as the annotators did.

### Result: CNN/DM fails condition 1, the opposite way from XSum

| Jev `material_error` vs the majority label | Value | Limit | Pass? |
|---|---:|---:|---|
| False-fail rate (faithful called error) | 1.4% (10/698) | 20% | yes |
| False-pass rate (error called clean) | **19.9%** (110/552) | 2% | **no** |
| Uncertain share | 20.8% | | |
| Kappa on confident decisions | 0.73 | | |
| AUC of `p_material_error` | 0.90 | | |
| Spearman with FRANK `Factuality` | 0.69 | | |

Under the pre-registered rule, CNN/DM does not enter semantic scoring with these judges.

**Secondary conditions (same rule outcome):**

| Condition | False-fail | False-pass |
|---|---:|---:|
| First 512 tokens as source | 2.7% | 17.8% |
| Reference blank | 1.1% | 20.1% |
| Unanimous label (348 faithful) | 0.6% | 43.5% |
| FRANK's own `Factuality == 1.0` as the label (post hoc) | 2.2% | 19.5% |
| Second judge, 280-item sample (within-label rates) | 4.3% | 37.1% |
| Jev on the same 280 items | 0.7% | 27.9% |

- **Truncation is not the problem.** Unlike XSum, cutting the source to the 512 tokens NCM would read barely changes the result.
- **The reference does not anchor the judge here.** Blanking it changes nothing.

### Where the false passes come from (post hoc)

**By system:** the false passes concentrate on the strongest systems. bart passes 62% of its error summaries and bert_sum 41%, against s2s at 2%. The better systems make subtler errors.

**By error type:** among the error summaries, Jev's false-pass rate depends on what the annotators agreed was wrong. Agreement here means 2 or more annotators named the same category in a sentence.

| Agreed error type (only this group) | Jev false-pass |
|---|---:|
| Semantic frame only: wrong entity, relation or circumstance | 7.3% (14/192) |
| Discourse only: coreference or linking | 45% (35/77) |
| Content verifiability only: out-of-article or grammar | 20% (15/74) |
| An error, but no category with 2 votes | 28% (34/123) |

Most false passes are discourse and grammar problems, or errors the annotators could not agree on. Our judge's question asks whether the source supports the summary, and these may fall outside it. The second judge agrees with Jev more than with the annotators.

Even on plain factual errors (semantic frame only), though, Jev passes 7.3%, above the 2% gate.

**Gold-reference side check (no human labels):** Jev calls 34% of the CNN/DM reference highlights clean, 17% error and 49% uncertain. This is much less severe than XSum, where most gold summaries were rejected, but CNN/DM highlights are not all supported by the article either.

### Decision

Under the pre-registered rule, CNN/DM does not go forward, so no CNN/DM fine-tune proposal follows from this check.

The failure is the opposite of XSum's:
- **XSum:** the judges rejected summaries humans found faithful.
- **CNN/DM:** the judges are lenient on errors that humans flag.

As a ranking signal the judge is good: AUC 0.90, against 0.78 on XSum, with kappa 0.73 against 0.26. As a pass/fail gate at the frozen thresholds it is not safe on CNN/DM.

Two follow-ups would each need new approval:
1. Add a judge question about coreference and discourse, and re-run this check as a new protocol version.
2. Use CNN/DM only with a ranking-style use of the judge, never as a pass rate.

Project API spend to date: $63.97 + $2.59 = **$66.56**.

### Follow-up: redesigned Jev questions (candidate protocol v2)

The owner asked for new questions or decision criteria, with a $15 cap.
- **Tuning:** FRANK validation only (375 summaries). Design and thresholds were frozen in [spec §11](../superpowers/specs/2026-12-03-cnndm-judge-check-design.md#11-addendum-2026-12-03-jev-question-redesign-frozen-before-test), commit `612e8a3`.
- **Test:** scored once (875 summaries).
- **Design:** per-sentence Nouls (fragment, wrong entity, wrong place, unsupported detail, and others) and the v1 question, combined by a small logistic model in code (`scripts/cnndm_jev_v2.py`).

| Test split (875) | AUC | False-fail | False-pass | Uncertain |
|---|---:|---:|---:|---:|
| v1, frozen 0.2–0.8 | 0.90 | 1.2%* | 19.6% | 20.3% |
| **v2, frozen thresholds** | **0.92** | **9.5%** (47/493, CI 7.2–12.4) | **0.3%** (1/382, CI 0.0–1.5) | **50.9%** |
| v2, forced 0.5 cut (no abstaining) | 0.92 | 5.1% | 27.2% | 0% |
| v2 at 0.3–0.7 (post hoc, not pre-registered) | 0.92 | 1.6% | 15.4% | 17.5% |
| v2 on agreed items (481)† | 0.99 | 3.6% | 0.0% | 42.6% |
| v2 on contested items (394) | 0.78 | 15.4% | 0.7% | 60.9% |

\* v1 on the test split only (test AUC 0.904); its whole-dataset figures are above.
† Agreed: all three annotators found the summary faithful, or all three flagged the same sentence.

**Reading, as pre-registered:**
1. **The gate passes:** false-pass ≤ 2% and false-fail ≤ 20%.
2. **"Confident" fails:** the uncertain share is 50.9% against the 20.8% target. The v2 judge reaches the gate by abstaining on half the summaries.

**Why it plateaus.** On validation, one human annotator against two who agree has false-pass 15% and false-fail 23%.
- Where the annotators agree, v2 is near-perfect: AUC 0.99, and 1.2% false-fail and 10% false-pass even at a forced cut.
- Where they disagree, no judge can match the majority label reliably.
- More question wording is unlikely to help much. Every logistic combiner tried on validation landed at a grouped-CV AUC of 0.90–0.92.
- At about v1's level of abstention (0.3–0.7, post hoc), v2 cuts false-pass from 19.6% to 15.4%. Reaching 2% needs about half the items left uncertain.

**By system:**
- bart has the most uncertain items (73%) and the only false pass.
- s2s has 47% false-fail, but only 36 faithful s2s summaries.

**Spend:** $0.59 of the $15 cap. Project total: **$67.15**.

**What it enables (needs owner approval).** CNN/DM could enter semantic scoring as protocol v2 with an explicit three-way outcome: pass, fail, or uncertain.
- About half the summaries would be uncertain.
- Uncertain items would go to a person or be reported as a separate share.
- The second judge cannot fill this role on CNN/DM: its false-pass on the stratified sample was 37.1%.

#### Two views: agreed summaries and all summaries (post hoc)

The owner asked whether summaries that the annotators dispute should be dropped. **Decision: keep both views.** The all-summaries result stays the gate. The agreed-only result is reported next to it and does not replace it.

**Agreed-only numbers.** Refitted on the 208 agreed validation summaries, using the frozen feature set and regularization. The thresholds were re-tuned on validation out-of-fold predictions only (lo 0.067, hi 0.260; grouped-CV AUC 0.974). Then the refit was applied once to the 481 agreed test summaries (247 faithful, 234 error; AUC 0.99). No API calls: `python scripts/cnndm_jev_v2.py agreed-posthoc`, output `runs/p14-cnndm-jev-v2/agreed-posthoc.json`.

| Agreed test summaries (481) | False-fail | False-pass | Uncertain | Accuracy when decided |
|---|---:|---:|---:|---:|
| All 875, frozen v2 (for comparison) | 9.5% | 0.3% | 50.9% | — |
| Agreed refit, re-tuned thresholds | 4.9% | 0.0% | 35.3% | 96.1% |
| Agreed refit, 0.3–0.7 | 0.0% | 4.7% | 10.6% | 97.4% |
| Agreed refit, forced 0.5 | 0.8% | 12.0% | 0% | 93.8% |

**This is post hoc.** The analysis was chosen after the test result was known, so it is not a pre-registered result. The thresholds did not see test data.

**What the agreed view shows.** On clear cases, Jev is strong: about 97% accurate when it decides, with about one summary in ten left uncertain. To get false-pass to 2% even on clear cases, it still abstains on about a third.

**Why it does not replace the gate.**
- Dropping disputed summaries changes the test, not the judge.
- NCM's own summaries will have no annotator-agreement label. Disputed-style summaries will still occur: they were 45% of the FRANK test set (394 of 875).
- On those summaries Jev is weak: AUC 0.78, and at a forced 0.5 cut it passes 54% (80/148) of the ones the majority marked as errors.
- Agreed-only numbers would therefore overstate how Jev does on real output.

**How the two views are used.**
- **All summaries:** the gate, because it reflects what NCM's output will contain.
- **Agreed summaries:** reported beside it, to show how Jev does on clear errors.
- **Uncertain summaries:** go to a person or are reported as a separate share.

To make "all three annotators agree" the official CNN/DM label rule would need a new protocol version with owner approval. Its validation would be weaker, because the FRANK test set has been seen; fresh labelled data would be needed to confirm it.

## Semantic appendix: P1.4a pilot (inputs 0-24)

**Status:** Stages 1-3 (calibration, pilot, second judge, owner review) are complete for XSum and WMT14 inputs 0-24, all 64 candidates each (3,200 items). The full 200-input WMT14 run (stage 4) is reported in [its own section](#semantic-evaluation-wmt14-full-stage-p14a-stage-4-inputs-0-199). Sudoku keeps its deterministic checker and is not part of this appendix.

Labels in this section: **Jev-scored** (Jev's decision alone), **judge-resolved** (Jev, with Jev-uncertain items replaced by a confident second-judge decision), **owner-reviewed** (the owner's blind verdict). None of these is "verified". That word stays reserved for Sudoku's checker.

### Protocol

- Judges: Jev `jev-1.14.0` (TypeSafe) and a second judge, `claude-opus-5-5`, through the Message Batches API.
- Frozen protocol: `configs/phase1/semantic-protocol.json`, `protocol_hash` `767ff5895192…`, frozen 2026-12-03T08:23:29Z in commit `8c24d65`, before any held-out scoring.
- Decision rule: pass if `p_task_valid >= 0.8` and `p_material_error <= 0.2`. Fail if `p_task_valid <= 0.2` or `p_material_error >= 0.8`. Otherwise uncertain. Uncertain, errored and missing items never count as passes.
- Thresholds: the owner chose (0.8, 0.2) over the rule's choice (0.6, 0.4). The 2% false-pass gate did not bind at any of the 16 grid pairs, so the rule's least-uncertain pair had no evidence behind it. The reason is recorded in the protocol.
- XSum candidates are judged against the 512-token source prefix the model read.
- Analysis: `runs/p14-semantic-analysis-v1/semantic-analysis.json`. Bootstrap: 5,000 input-level resamples, seed `20261112`, the same function as the main report. With 25 inputs, intervals are wide.

### 1-4. Pass-within-K

Lexical oracle is best-of-first-K ROUGE-L (XSum) or sentence chrF (WMT14), in points. The other columns are the share of the 25 input pools with at least one pass among the first K candidates, with 95% intervals.

**WMT14**

| K | Lexical oracle | Jev-scored | Judge-resolved | Reference-equivalent | Pools with an uncertain item |
|---:|---:|---:|---:|---:|---:|
| 1 | 42.77 | 0.04 (0.00-0.12) | 0.08 (0.00-0.20) | 0.04 (0.00-0.12) | 0.20 |
| 4 | 50.76 | 0.08 (0.00-0.20) | 0.20 (0.08-0.36) | 0.16 (0.04-0.32) | 0.40 |
| 16 | 54.63 | 0.16 (0.04-0.32) | 0.40 (0.20-0.60) | 0.36 (0.16-0.56) | 0.72 |
| 64 | 58.06 | 0.28 (0.12-0.48) | 0.40 (0.20-0.60) | 0.56 (0.36-0.76) | 0.88 |

**XSum**

| K | Lexical oracle | Jev-scored | Judge-resolved | Reference-equivalent | Pools with an uncertain item |
|---:|---:|---:|---:|---:|---:|
| 1 | 25.12 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 | 33.10 | 0.00 | 0.04 (0.00-0.12) | 0.00 | 0.08 |
| 16 | 37.64 | 0.00 | 0.04 (0.00-0.12) | 0.00 | 0.12 |
| 64 | 41.74 | 0.00 | 0.08 (0.00-0.20) | 0.00 | 0.44 |

Jev decisions over the 1,600 candidates per task: WMT14 22 pass, 1,350 fail, 228 uncertain. XSum 0 pass, 1,566 fail, 34 uncertain. No errors or missing items. The second judge resolved 262 Jev-uncertain items: WMT14 48 pass, 172 fail, 8 uncertain; XSum 13 pass, 20 fail, 1 uncertain.

The lexical-oracle column was checked independently: rescoring the raw candidate and reference files with `rouge_score` and `sacrebleu` reproduced every value exactly. XSum K=1 also matches the per-candidate ROUGE-L saved in Phase 1.

**Reading the curves.** On WMT14, semantic pass-within-K grows with K, as the lexical oracle does, but from a much lower level. At K=64, about a quarter to a half of pools contain a candidate the judges accept. On XSum, the semantic curves are flat at or near zero while ROUGE-L rises by 16.6 points. Do not read this as "XSum candidates are all wrong". See the limitation below.

### XSum task-validity limitation

XSum references are often not fully supported by their source articles (spec §5.2). This pilot confirms it strongly. On the 50 calibration inputs, Jev passed the unmodified reference 16 times out of 50, and the second judge 21 times out of 50. Both judges therefore reject most gold summaries. Calibration measures false passes reliably, but it cannot measure false fails on XSum task validity, because there are no trusted known-right cases. A zero Jev-scored XSum curve is a property of the task and the judges, not evidence about NCM sampling. For WMT14 the judges passed the unmodified reference 43 out of 50 times (Jev) and 49 out of 50 (second judge).

TypeSafe's documentation (checked 2026-12-02) says nothing about non-English input. WMT14 results rest only on this project's calibration and audit.

### 5. Judge error

Synthetic false passes on known-wrong cases at (0.8, 0.2):

| Fault type | XSum n | Jev false passes | Second-judge false passes | WMT14 n | Jev false passes | Second-judge false passes |
|---|---:|---:|---:|---:|---:|---:|
| Borrowed sentence | 50 | 0 | 0 | 50 | 0 | 0 |
| Entity swap | 40 | 0 | 0 | 32 | 0 | 0 |
| Negation flip | 43 | 0 | 0 | 30 | 0 | 0 |
| Number change | 4 | 0 | 0 | 23 | 0 | 0 |
| Dropped clause | 5 | 1 | 1 | 13 | 0 | 0 |
| **All** | 142 | 1 (0.7%) | 1 (0.7%) | 148 | 0 | 0 |

Both judges passed the same XSum dropped-clause case (input 20), which is excluded from the gate. Number-change and dropped-clause counts on XSum are small, so their rates are weak.

**Audit of confident Jev verdicts.** A stratified sample of 72 confident verdicts (seed `20261203`) was sent to the second judge. It disagreed on 2, both WMT14. The reweighted disagreement rate is 1.9% overall, 4.0% for WMT14 and 0% for XSum.

**Owner review (owner-reviewed).** The owner reviewed both disagreements blind, seeing only source, reference and candidate:

- `wmt14:test:17:candidate:2` (Jev pass, second judge fail): owner verdict **error**. "Per direction" is lost and the phrasing is unnatural. The owner agreed with the second judge.
- `wmt14:test:18:candidate:39` (Jev fail, second judge pass): owner verdict **error**. The candidate says "two two radar sensors". The owner first answered "can't tell" and changed it after the duplicated word was pointed out. The note records the change. The owner agreed with Jev.

Each judge was wrong once out of two disputed items. The adjusted confident-error estimate for WMT14 is therefore 2.0% for each judge. This counts only errors where the judges disagree, so it is a lower bound, and it rests on n=2.

### 6. Threshold sensitivity

Jev-scored pass-within-K at K=64 when one threshold moves one grid step:

| (high, low) | WMT14 K=64 | Pools with uncertain | XSum K=64 | Pools with uncertain |
|---|---:|---:|---:|---:|
| (0.8, 0.2) frozen | 0.28 | 0.88 | 0.00 | 0.44 |
| (0.7, 0.2) | 0.36 | 0.80 | 0.00 | 0.32 |
| (0.9, 0.2) | 0.20 | 0.92 | 0.00 | 0.60 |
| (0.8, 0.1) | 0.20 | 0.92 | 0.00 | 0.48 |
| (0.8, 0.3) | 0.36 | 0.76 | 0.04 | 0.40 |

At K=64 the WMT14 result moves by ±0.08 for a one-step change. Lower K values are less sensitive. XSum stays at or near zero at every neighbour.

### 7. Spend

| Stage | Judge | Requests | Input tokens | Output tokens | Mean latency | Cost (USD) |
|---|---|---:|---:|---:|---:|---:|
| Probes (3 runs) | both | 18 | 23,140 | 950 | — | 0.03 |
| Calibration | Jev | 490 | 446,559 | — | 0.05 s | 0.02 |
| Calibration | second | 490 | 808,254 | 106,933 | batch | 2.69 |
| Pilot | Jev | 3,184 (+16 reused) | 2,946,182 | — | 0.05 s (p95 0.06 s) | 0.12 |
| Uncertain resolution | second | 262 | 375,485 | 98,479 | batch | 1.74 |
| Audit | second | 72 | 114,385 | 16,571 | batch | 0.39 |
| **Total (analysis)** | | | | | | **4.99** |

The analysis spend table omits two second-round probe runs (`p14-jev-probe-v2`, `p14-second-probe-v2`, $0.03 together), so the true project total is $5.01. Jev costs about $0.00004 per item and the second judge about $0.0066, roughly 170 times more. The owner approved a $15 cap for the second-judge pilot stage, and it used $2.13.

### Decision

The semantic pilot supports using judges on WMT14, with calibrated false passes near zero and a small audited disagreement rate. It does not support semantic claims on XSum under the current task definition. Before XSum semantic scoring can mean anything, it needs either a different correctness question (for example, supported by the source without reference to the gold summary, with the bar recalibrated) or trusted known-right cases. Stage 4 later scored all 200 WMT14 inputs (see its section). XSum was not scored at stage 4, because doing so would repeat the same limitation.
