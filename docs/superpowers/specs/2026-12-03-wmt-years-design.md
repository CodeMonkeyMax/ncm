# P1.8 WMT de-en newstest2015-2019 on the released WMT14 checkpoint (pre-registration)

Status: pre-registered 2026-12-03, before any generation or judging on these sets.

## Question

WMT14 is the one text task where the semantic judges hold up. Do the Phase 1 WMT14 findings
(greedy level, pass-within-K gain, lexical-vs-semantic gap) hold on five later test years? Do the
judges agree with WMT human Direct Assessment (DA) scores on de-en?

## Data

`scripts/prepare_wmt_extension.py` builds `.local/artifacts/phase1-ext/prepared/wmt15..wmt19/`.
Each set has the first 200 de-en pairs of that year's official test set, in file order, the same
rule as WMT14.

| Set | Source | Rows in full test set |
|---|---|---|
| wmt15 | HF wmt/wmt15 de-en test (newstest2015) | 2,169 |
| wmt16 | HF wmt/wmt16 de-en test (newstest2016) | 2,999 |
| wmt17 | HF wmt/wmt17 de-en test (newstest2017) | 3,004 |
| wmt18 | HF wmt/wmt18 de-en test (newstest2018) | 2,998 |
| wmt19 | sacrebleu wmt19 de-en (newstest2019; HF has no test split) | 2,000 |

newstest2019 de-en has only German-original sources. Earlier years mix German-original and
English-original (translationese) sources. These years are after the WMT14 training data, so
we expect no overlap. We do not check this.

## Generation (GPU)

For each year, at the frozen WMT14 settings:
1. Greedy baseline, K=1 (`--greedy-baseline`, seed 20261112).
2. K=64 pool (T=0.7, top_k=100, top_p=0.95, seed 20261112).

Estimated time: about 30 minutes per year, so about 2.5 GPU-hours in all. Years run one at a
time, in the background, with a PID file so the owner can stop a run (UPS risk).

## Judging (API)

Protocol: the frozen semantic protocol (`configs/phase1/semantic-protocol.json`), Jev thresholds
(0.8, 0.2), unchanged. Each year's pool goes through the existing scripts. The environment
variable `NCM_WMT14_POOL_RUN` points them at that year's pool. Outputs go to
`runs/p14-wmtYY-*`.

1. **Jev on every candidate**: 5 x 12,800 items, deduplicated; about $0.4 per year.
2. **Second judge only where it matters.** Use the stage-4 pruning: only Jev-uncertain items
   ranked before their pool's first confident Jev pass. Then compute bounds for each year at
   K=64. The lower bound is the Jev-scored rate. The upper bound counts every input that has a
   pruned uncertain item as a pass.
   - If upper minus lower is 2 points or less, report the bounds and send nothing.
   - Otherwise, send that year's pruned uncertain items to the second judge (Message Batches).
3. **Audit**: 20 confident Jev verdicts per year (100 in all), stratified as in stage 4, scored
   by the second judge. We only report the disagreement rate; there is no owner review unless
   it exceeds 5%.

Spend cap: $60 for P1.8 in all. Stop and report if one year's second-judge estimate is over $15.
Stage 4 (WMT14, 200 inputs) cost $9.87.

## Human check: WMT DA (RicardoRei/wmt-da-human-evaluation, Apache-2.0)

- Draw 400 de-en segments from the newstest2017-2019 DA rows (system outputs, not NCM output).
  Stratify by DA z-score quartile, 100 per quartile, seed 20261203.
- Amendment, made before any judging: keep only rows with 2 or more annotators (single-annotator
  DA is noisy), news domain, and deduplicate (source, output) pairs. That leaves 22,532 eligible
  rows.
- Score each (source, reference, system output) with Jev and the second judge. Use the same
  questions as the NCM items.
- Report:
  - Kendall tau and Spearman rho between Jev p_equivalent and DA z;
  - AUC of p_equivalent for top versus bottom DA quartile;
  - the pass rate per DA quartile for each judge.
- Expected cost: about $3.
- This tests the judges on translation quality as humans scored it. It does not score NCM
  output.

## Measures, per year

- Greedy: corpus BLEU and chrF (sacrebleu), Jev-scored pass rate.
- K in {1, 4, 16, 64}:
  - lexical oracle (sentence chrF);
  - Jev-scored, judge-resolved (or bounds), and reference-equivalent pass-within-K;
  - input-level bootstrap 95% intervals.
- Pooled over the five years, and compared side by side with WMT14 stage 4.

## Labels

"Jev-scored" and "judge-resolved" as in Phase 1. No "verified" label for translation.

## Limits

- 200 sentences per year, the first in file order; this is a few documents, not a random draw.
- One checkpoint and one sampling seed.
- The DA check uses MT system outputs, whose errors differ from NCM's.
