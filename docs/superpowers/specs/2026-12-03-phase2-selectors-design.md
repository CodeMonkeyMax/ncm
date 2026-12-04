# Phase 2: Reference-Free Selectors on Saved Pools — Design

**Status:** Revision 2, **approved by the owner 2026-12-03** ("Ok, this all sounds good to me"), with the §8 decisions as written: scope, a 5 GPU-hour cap, a $12 API cap, 2015-2019 as the replication set, no second judge as a selector, and the §5 decision rules. When approved, no selector, GPU job or judge call had been run for Phase 2. This note is the "separate Phase 2 proposal" that the P1 → P2 gate in the [Phase 0/1 plan](../../implementation-phases-0-1.md) requires.

**Revision 2 adds the P1.7 and P1.8 evidence** (see the [Phase 1 report](../../results/phase1-report.md)):
- **Sudoku at 25 clues becomes the main exact task** (§2). It has the largest headroom in the project, with greedy at 43% and best of 64 at 86%. x25's test results are already known, so a new 25-clue test set is drawn (§4).
- **WMT 2015-2019 become the replication set** (§5). They hold 1,000 inputs that no selector has seen. This replaces the old decision 4, which proposed to sample a second WMT14 replicate.
- **The DA check now supports the judge guardrail.** Pass rates rise across human-score quartiles, from 10% to 61% for Jev and from 25% to 84% for the second judge.
- **Training runs in parallel** (§6a). T1a's fine-tuned model is a second way to close the same 25-clue gap, so Phase 2 measures sampling plus selection against training.

## 1. Why now

Phase 1 shows that good candidates exist in the pools. It does not show that anything can find them without the reference. That is the Phase 2 question in the [experiment plan](../../experiment-plan.md) (H2).

| Task | Greedy | Single sample (rank 0) | Best within 64 (Oracle@64 or pass-within-64) | Source |
|---|---:|---:|---:|---|
| Sudoku hard, exact | 84.5% | 78.0% | 99.0% (+14.5 vs greedy, CI 10.0 to 19.5) | P1.6 |
| WMT14, sentence chrF | 45.97 (derived: 43.86 + 2.11) | 43.86 | 59.87 | P1.4 |
| WMT14, corpus BLEU | 18.67 | 15.25 | — | P1.4 |
| WMT14, Jev-scored pass-within-K | not scored | 0.035 | 0.39 | P1.4a |
| WMT14, judge-resolved pass-within-K | not scored | 0.135 | 0.605 | P1.4a |
| Sudoku at 25 clues (x25, 172 puzzles), exact | 43.0% | 35.5% | 85.5% (majority of 64: 72.1%) | P1.7 |
| Sudoku at 23-27 clues (ext23), exact | 9.5% | 4.5% | 19.0% | P1.7 |
| WMT 2015-2019 pooled (1,000 inputs), judge-resolved pass-within-K | not scored | 0.120 | 0.523 | P1.8 |
| WMT 2015-2019, sentence chrF, best within 64 | greedy corpus chrF 51.0-54.8 | 47.5-52.3 | 61.2-67.0 | P1.8 |

- A single sample is worse than greedy on both tasks. So a selector must beat **greedy**, not rank 0.
- On Sudoku hard, a reference-free rule checker already picks a correct grid in 198/200 pools. This was a post-hoc check on test data.
- XSum cannot be scored. In P1.4b, against human labels, Jev's false-pass rate was 4.3% (limit 2%) and its false-fail rate was 51% (limit 20%).

**This note replaces the Phase 1 report's opening recommendation** ("XSum first, WMT14 cautiously"). That line was written before P1.4b.

## 2. Scope

| Task | In scope | Ground truth for scoring | What it can show | What it cannot show |
|---|---|---|---|---|
| **WMT14 de-en** (main task) | Yes | References (BLEU, chrF) and judge labels | Whether a selector that never sees the reference beats greedy on natural language | Factual truth; judge labels are estimates, never "verified" |
| **WMT 2015-2019 de-en** (replication) | Yes, test only | References and judge labels | Whether the frozen WMT14 selector win repeats on 1,000 new inputs | Anything tuned on them: no selector setting is chosen here |
| **Sudoku 25 clues** (main exact task) | Yes | Exact checker (verified) | Whether consensus or likelihood closes a large gap (43% → 86%) without the checker. This is where sampling plus selection and training (T1a) compete | Natural language |
| **Sudoku hard, 30 clues** (sanity task) | Yes | Exact checker (verified) | Whether consensus or likelihood picks correct answers or only popular ones | Anything about natural language. The rule checker is a near-ceiling result (198/200) that only exact tasks have |
| Sudoku 23-27 clues (ext23) | Exploratory only | Exact checker | Behaviour far outside training (best of 64 is only 19%) | A selector effect: the headroom (about 10 points) is too small to test with 200 puzzles |
| XSum | No | — | — | The judges failed P1.4b. Any XSum selector score would be uninterpretable |
| Sudoku easy, medium | No | — | — | Greedy solves 99.0% and 97.5%. There is no headroom |

**Sudoku limits.** Every test puzzle has one solution, so all grids that pass the rule check are the same grid. The tie-break between passing grids therefore does nothing. It matters only as a fallback in the 2 pools where no grid passes. The useful Sudoku test is a different one: do selectors *without* the checker (majority, MBR, likelihood) beat greedy? The pool has 81.8% duplicates and a mean of 11.65 unique grids per puzzle, so correlated wrong modes can win a vote.

## 3. Selectors

All selectors read only the source, the candidates and (where stated) model scores. None reads `references.jsonl`. Names follow the experiment plan's Phase 2 table.

| ID | Plan name | Method | WMT14 | Sudoku hard | Needs |
|---|---|---|---|---|---|
| B0 | baseline | Greedy output | yes | yes | existing |
| B1 | baseline | Rank 0 (first sample) | yes | yes | existing |
| B2 | Random | Uniform pick. Sentence chrF and Sudoku exact rate: exact expectation (pool mean). Corpus BLEU is not linear, so use 100 random draws (seed 20261112) and report their mean and spread | yes | yes | existing |
| S1 | Majority | Most frequent exact text. Ties go to MBR | yes (6% duplicates, weak) | yes | existing |
| S2 | MBR | Highest mean utility to the other K−1 candidates. Utility: sentence chrF (WMT14), cell agreement (Sudoku) | yes | yes | CPU only |
| S3 | Diversity-aware MBR | S2 over unique texts, each counted once | yes | yes | CPU only |
| S4 | Verifier: likelihood | Highest model log-prob of the sampled concepts (raw sum and per-position mean) | yes | yes | GPU re-run (§3.1) |
| S5 | Verifier: Jev, source only | Highest Jev score with `reference` blank. Score = `p_task_valid × (1 − p_material_error)` | yes | no | API, new calibration (§3.2) |
| S6 | Verifier: rule checker | Any valid, clue-keeping grid. Fallback when none passes: S2 | no | yes | existing (`check_sudoku_selector.py`) |
| S7 | Hybrid | WMT14: S2 restricted to the top-n by S5 (n tuned on dev). Sudoku: S6, then S2 | yes | yes | as parts |
| O | Oracle@K | Best candidate by reference. Upper bound only, not a selector | yes | yes | existing |

Every selector runs at K = 1, 4, 16 and 64 on the first K candidates of the saved nested pools:
- `p13-wmt14-test200-k64-v1` (WMT14 test) and `p16-sudoku-hard-test200-k64-v1` (30 clues);
- `p18-wmt15-k64-v1` to `p18-wmt19-k64-v1` (replication, frozen selector only);
- `p2-sudoku-c25-test200-k64-v1` (new 25-clue test pool, §4);
- `p17-sudoku-x25-k64-v1` and `p17-sudoku-ext23-k64-v1`: exploratory only, because their pool statistics were already seen in P1.7.

On Sudoku, every 25-clue puzzle also has exactly one solution, so the Sudoku limits above still hold. The 25-clue pools are more varied, with 38 distinct grids per x25 pool against 11.65 at 30 clues. So correlated wrong modes are a real risk there.

### 3.1 Likelihood is not stored

The candidate rows hold text and timing only. The sampled concept indices were not saved, so we cannot re-score from text. The model samples multi-level VQ concept indices (`_sample_level` in upstream `models/next_concept.py`). A deterministic decode with penalties then turns them into tokens.

To get log-probs:
1. Add an option to `sample_candidates.py` that records, per candidate, the log-softmax of each chosen concept index. Record it at temperature 1 and under the truncated sampling distribution. This changes the sampler adapter hash.
2. Re-run the frozen test pools with the same seeds. Check that every candidate text and error field matches the frozen pool exactly. If any differs, drop S4 for that task and report why.
3. Capture greedy log-probs in the same way.

Cost: one regeneration per pool, about 27 min (Sudoku hard) and 30 min (WMT14), plus dev pools (§4).

### 3.2 Jev without the reference needs its own calibration

The Phase 1 Jev protocol always had the reference. P1.4b (post hoc) showed that the reference anchors the judge. Without the reference, the judge compares a German source with an English candidate, which Phase 1 never calibrated. TypeSafe's documentation says nothing about non-English input.

Before any S5 scoring on test:
1. Write a new protocol version (blank `reference`, same questions and thresholds). Freeze it with a new `protocol_hash`.
2. Run it on the WMT14 items of the Phase 1 calibration set.
   - Gate: false-pass at most 2% on known-wrong items, as in Phase 1.
   - Also report false-fail on the unmodified references, which serve as known-right candidates.
3. If the gate fails, drop S5 and S7 for WMT14 and report the failure.

The second judge is not used as a selector. At about $0.0066 per item, 12,800 items would cost about $85 (owner decision 5).

## 4. Evaluation

**Dev/test discipline.**
- Selectors are designed and tuned only on dev data:
  - WMT14: 50 inputs in `.local/artifacts/phase1-dev/prepared/wmt14`.
  - Sudoku hard: puzzles 1000-1049 in `.local/artifacts/phase1-dev/prepared/sudoku-hard`.
- Tuned settings: MBR utility details, S4 raw versus mean, S7 top-n, fallbacks.
- **Existing dev pools are K=4 only.** Tuning at K=16 and K=64 therefore needs new dev pools: 50 × 64 per task, same frozen sampling settings and seed scheme, with log-prob capture. This is the only new sampling, and the reason for it.
- Freeze the selector code, settings and one primary selector per task, and commit them, before any test selection is scored.
- Dev greedy on Sudoku hard is 94% against 84.5% on test. Dev may be easier, so dev tuning has limited value there.
- The rule checker's 198/200 is already known on test. It is a sanity ceiling, not a result.

**New 25-clue sets (revision 2).** x25's majority vote (72.1%) and oracle (85.5%) are already known, so x25 cannot be a clean test set. Instead:
- **Test:** 200 new puzzles at exactly 25 clues, made with `scripts/make_sudoku_train.py` (new name and seed).
- **Dev:** 50 more puzzles at 25 clues from the same generator, with a different seed.
- **Exclusions:** both sets exclude the released grids and all P1.7 grids, as the training data does. They also exclude every grid in the T0 and T1 training sets, so that a T1a model can be scored on the same test.
- **Pools:** K=64 at the frozen Sudoku-hard settings (T=2.1, top_p 0.95, seed `20261112`), plus greedy, with log-prob capture (§3.1).
- **Shift from x25:** x25 thins the released grids, while these come from our generator. A puzzle-source shift is possible, so the report gives the released model's greedy on both.

**WMT replication discipline.** The 2015-2019 pools are used only after the WMT14 primary selector and its settings are frozen and committed. Their reference-based Jev labels already exist. Second-judge labels are needed only for the frozen selector's K=64 picks that Jev left uncertain.

**Leak guard.** The selector script never opens a references file. A test runs it with the references removed and checks that the output is identical.

**Metrics.**

| Task | Primary | Secondary |
|---|---|---|
| Sudoku hard | Exact and valid rate (verified) | Clue preservation; pools where the majority is wrong but a correct grid is present |
| WMT14 | Corpus BLEU (sacreBLEU) | Sentence chrF; Jev-scored pass rate of selected outputs; judge-resolved pass rate at K=64 |

- **Intervals:** paired bootstrap over the input IDs, 5,000 resamples, seed 20261112 (`bootstrap_mean_interval` in `analyze_phase1.py`). For corpus BLEU, recompute corpus BLEU on each resample. Phase 1 gave no BLEU interval.
- **Gap recovered:** (selector − greedy) / (Oracle@K − greedy), per metric.
- **Compute:** GPU-seconds per selected output (K generations, plus re-scoring and selector time), next to greedy's single generation. Also API cost per output for S5.
- **Judge labels for selected outputs:**
  - Jev reference-based labels exist for all 12,800 test candidates and cost nothing to reuse.
  - Greedy outputs were never judged. They need 200 Jev calls, plus second-judge calls on Jev-uncertain items.
  - Judge-resolved labels exist only for items before each pool's first confident Jev pass. Picks after that need new second-judge calls. To bound cost, do this only for K=64 picks.
  - Labels are "Jev-scored" or "judge-resolved", never "verified".
- **Circularity.** Do not grade a selector only by the signal it optimizes (plan principle 4).
  - S5 must not be judged mainly by reference-based Jev. Its evidence is BLEU, chrF and the second judge.
  - S2 uses candidate-to-candidate chrF. Its evidence leans on BLEU and the judges, not on reference chrF alone.

**The plan's five Phase 2 questions, and how this note answers them:**
1. Consensus versus correctness: S1 and S2 on Sudoku against exact truth, and S1 and S2 on WMT14 against judge labels.
2. Correlated wrong modes: count the pools where S1 picks a wrong text that holds the most votes while a correct one is present.
3. Share of Oracle@K captured: gap recovered.
4. Cost: GPU-seconds and API cost per output.
5. Diversity: S3 versus S2.

## 5. Decision rules (fixed in advance)

- **Primary comparison:** one per task, at K=64, against greedy. All other selectors and K values are exploratory. They are reported in full, but none is called a win.
- **Choosing the primary selector on dev (fixed now, as in P1.6 §5a):**
  - WMT14: the default is S2 (MBR-chrF). Switch to another selector only if it beats S2 on dev corpus BLEU at K=64 by at least 0.5 BLEU and meets the guardrail below on dev. On a tie, keep the cheaper selector.
  - Sudoku hard: choose from S1-S4 only, with S2 as the default. Switch only if another selector solves at least 3 more dev puzzles at K=64. S6 (rule checker) is never the primary, because it wins by construction.
- **WMT14, selector beats greedy** if all three hold on test inputs 0-199:
  1. the 95% CI of corpus BLEU (selector − greedy) is above zero;
  2. the 95% CI of sentence chrF (selector − greedy) is above zero;
  3. guardrail: the CI of the Jev-scored pass-rate difference is not entirely below zero.
- **WMT14, strong result** (plan §5): it also gains at least 5% relative corpus BLEU over greedy, that is, at least 19.60 against 18.67.
- **Sudoku hard, non-checker selector beats greedy** if the 95% CI of the exact rate (selector − greedy) is above zero.
- **Sudoku sanity check:** S6 at K=64 must give 198/200. Any other count means a bug. Stop and investigate.
- **S4 and S5 are included only if** their prerequisites pass: exact text match after re-run (§3.1) and the calibration gate (§3.2).
- **Negative results** are reported in full, for example MBR choosing a popular wrong grid.
- **Sudoku 25 clues, non-checker selector beats greedy** if the 95% CI of the exact rate (selector − greedy) on the new 25-clue test is above zero. Primary: one selector chosen on the 25-clue dev set by the same rule as Sudoku hard (default S2; switch only for at least 3 more dev puzzles at K=64).
- **Sudoku 25 clues, matched-compute comparison** (reported, no win claimed): the primary selector at K=64 against T1a greedy (one sample) and T1a with the same selector at K=64, on the same 200 puzzles.
- **WMT replication:** the frozen WMT14 primary selector, run once on the 2015-2019 pools (1,000 inputs). The win **repeats** if the 95% CI of corpus BLEU (selector − greedy), computed on each year and on the pooled 1,000 inputs, is above zero pooled and the point estimate is positive in at least 4 of 5 years. The sentence-chrF and Jev guardrails from the WMT14 rule also apply to the pooled set.
- **Gate to Phase 3** (plan): a WMT14 win that repeats on the 2015-2019 replication.

## 6. Budget

| Item | Size | GPU (RTX 3080) | API (USD) |
|---|---|---:|---:|
| Dev pools with log-probs, WMT14 + Sudoku hard | 2 × 50 × 64 | about 15 min | — |
| Test pool re-run with log-probs, WMT14 + Sudoku hard | 2 × 200 × 64 | about 57 min | — |
| Greedy log-probs, dev + test | 2 × 250 | about 5 min | — |
| Selectors, MBR, bootstrap | CPU | — | — |
| Jev, blank reference: calibration | WMT14 calibration items (at most 490) | — | 0.02 |
| Jev, blank reference: dev + test pools (S5) | about 3,200 + 12,025 unique | — | 0.47 (worst 0.61) |
| Jev, reference-based: greedy outputs | 200 | — | 0.01 |
| Second judge: Jev-uncertain greedy and K=64 picks | about 45 per set × 8 sets | — | about 2.4 (worst 4.0) |
| *Revision 2 additions* | | | |
| New 25-clue test + dev pools with log-probs, plus greedy | 250 × 64 | about 35 min | — |
| Log-prob re-run of the 2015-2019 WMT pools (only if S4 is the WMT14 primary) | 5 × 200 × 64 | about 2.5 h | — |
| Jev, blank reference, on 2015-2019 (only if S5 or S7 is the primary) | about 60,000 unique | — | about 1.9 |
| Jev, reference-based: greedy outputs of 2015-2019 | 1,000 | — | 0.03 |
| Second judge: Jev-uncertain greedy and K=64 picks, 2015-2019 | about 45 per set × 10 sets | — | about 3.0 (worst 5.0) |
| **Total** | | **about 1.9 GPU-hours, or 4.4 if S4 is primary (cap 5)** | **about 7.8 (cap 12)** |

- Rates are from measured Phase 1 spend: Jev $0.37 / 12,025 items ≈ $0.00003 per item (the pilot measured $0.00004; the worst case uses $0.00004). Second judge ≈ $0.0066 per item.
- GPU estimates scale from Phase 1: 27-30 min per 200 × 64 pool.
- Without S4, GPU falls to the dev pools only (about 15 min).
- No API call runs before the owner approves a cap. Every judge script first runs with `--dry-run`.

**GPU safety (UPS).** The owner's GPU can overload their UPS.
- Every GPU job runs in the background and writes its PID to `runs/<run-id>.pid`.
- One GPU job runs at a time.
- Every job must be killable at any moment. The sampler resumes from per-input chunk files, so a kill loses at most the input in progress.
- The log-prob re-run starts only after a short smoke run (2 inputs) shows exact text match.

### 6a. Sharing the GPU with training

T0a (about 16 h) and then T1a (about 4.5 h) hold the GPU. Phase 2 work is ordered so that training is not interrupted:
1. **CPU and API only, during training:** selector code and tests, the leak guard, S1, S2 and S3 on the saved pools, the blank-reference Jev calibration, and building the new 25-clue sets.
2. **GPU, between training runs:** the new dev and test pools with log-probs. These are short (under 1 h each) and run one at a time, so power stays in the range the UPS has already handled.
3. **Same 25-clue test for T1a:** T1a is scored on the new 25-clue test set as well, so §5's matched-compute comparison needs no extra data.

## 7. Open questions

1. Is the concept log-prob a useful quality signal? Different concept sequences can decode to the same text, and the decode adds penalties.
2. Does concept length vary between candidates? If it does not, length normalization does nothing, and S4's two variants are the same.
3. Should S4 use temperature-1 log-probs or the truncated sampling distribution? This note records both and picks one on dev.
4. Does Jev work on a German source with an English candidate? The answer is unknown until the §3.2 calibration.
5. Is 50 dev inputs enough to tune S7's top-n? The primary-selector rule in §5 uses a margin for this reason, but the tuned settings may still be noisy.
6. How many K=64 picks will need new second-judge calls? The §6 figure assumes the Phase 1 uncertain share (22.5%).

## 8. Owner decisions needed

1. Approve Phase 2 as scoped: WMT14 (main), WMT 2015-2019 (replication), Sudoku 25 clues (main exact task, new test set), Sudoku hard (sanity). XSum stays excluded, and ext23 is exploratory only.
2. Approve the new pools (WMT14 and Sudoku dev pools, a new 25-clue test and dev set) and the log-prob re-runs, under a 5 GPU-hour cap, scheduled around training (§6a). Or approve without log-probs and drop S4.
3. Approve a $12 API cap for the blank-reference Jev calibration, S5 scoring and second-judge evaluation of selected outputs (WMT14 and 2015-2019).
4. Accept the 2015-2019 pools as the WMT replication set, with the repeat rule in §5. This replaces the earlier proposal to sample a second WMT14 replicate.
5. Confirm that the second judge is not used as a selector (about $85 for one test pool).
6. Approve the primary metric (corpus BLEU) and the decision rules in §5 before any test selection is scored.
