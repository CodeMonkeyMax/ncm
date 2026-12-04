# CNN/DM: Can Our Judges Score It? (Judge Check Against Human Labels) — Design

**Status:** Run 2026-12-03: condition 1 failed (false-pass 19.9%), so CNN/DM stays out. Results: [Phase 1 report](../../results/phase1-report.md#cnndm-judges-versus-human-labels-frank). Approved by the owner 2026-12-03 ("Your check is approved"), with all three §10 decisions: the scope and §6 rule, the FRANK download, and an $8 API cap. At approval, nothing had been downloaded or run, and no judge call had been made.

## 1. Question

XSum failed the human-label check (P1.4b): Jev rejected 51% of human-faithful summaries (limit 20%) and passed 4.3% of hallucinated ones (limit 2%). Its reference summaries are BBC ledes with facts the article never states, which helps explain this. CNN/DailyMail is the obvious replacement: its references are bullet-point highlights written from the article.

So the question is the P1.4b question, on CNN/DM:

> When human annotators find no factual error in a CNN/DM summary, does the judge accept it? When they mark an error, does the judge reject it?

**Why this comes first.** The released NCM summarizer was trained on XSum. Scoring CNN/DM properly needs a fine-tuned model, a GPU job like T2. This check costs a few dollars and no GPU. If the judges fail here, CNN/DM is out, and no GPU time is spent on it.

**What this check cannot show:** whether NCM is any good at CNN/DM. It tests the judges only.

## 2. Data

**Labels: FRANK** (Pagnoni et al., NAACL 2021, https://github.com/artidoro/frank, **MIT licence**).
- 2,250 annotated system summaries over CNN/DM and XSum test articles (README). Only the CNN/DM part is used (`dataset` field `cnndm`; systems `bart`, `pgn`, `bus`, `bert_sum`, `s2s`). The exact CNN/DM count is recorded at build time.
- `benchmark_data.json`: for each summary, the article, the reference summary and the system summary.
- `human_annotations_sentence.json`: for each summary sentence, the labels of 3 annotators: `NoE` (no error), an error category from the FRANK typology, or `OtherE`.
- FRANK's own validation/test split (by article) is kept in the records. We tune nothing, so the decision uses all CNN/DM items, and the split is reported as a check.

**Not used:**
- **AggreFact** (https://github.com/Liyan06/AggreFact). No licence is stated.
- **LLM-AggreFact** (Hugging Face `lytang/LLM-AggreFact`). It is gated and licensed CC-BY-ND-4.0.
- **SummaC.** Its benchmark re-packages other datasets, FRANK included.

**Copyright of the articles.** The CNN and Daily Mail articles in FRANK are news content. We use them for evaluation only, keep them under `.local/` (not in git), and do not redistribute them, as with Sudoku-extreme.

**Download needed (owner approval):** three files from the FRANK repository at a pinned commit. They are `benchmark_data.json` (7.8 MB), `human_annotations_sentence.json` (9.9 MB) and `human_annotations.json` (1.8 MB). Their SHA-256 hashes are recorded at download.

## 3. Items

- **`source`:**
  - **Primary:** the full article. Annotators read the whole article, so this tests the judge, not truncation.
  - **Secondary:** the first 512 GPT-2 tokens of the article, as the released NCM summarizer would read it. CNN/DM highlights often draw on the whole article, so this measures how much truncation alone would cost.
- **`candidate`:** the system summary as stored in FRANK.
- **`reference`:** the CNN/DM highlights from FRANK, as the frozen protocol expects.
- **Reference-blank variant (secondary):** the same items with `reference` blank. P1.4b showed that the reference anchors Jev: with it blanked, false-pass fell from 4.3% to 0.9%. Phase 2's source-only selector (S5) also needs this condition.
- **`instructions`:** "summarize the source article", as in Phase 1.
- **Judge wording, model IDs and `request_hash`:** unchanged from the frozen protocol (`protocol_hash` `767ff5895192…`).
- **Gold-reference side check:** Jev also scores each article's reference highlights as the candidate (full article, reference blank). On XSum, the judges rejected most gold summaries, which was the first sign of trouble. There are no human labels for these, so they are reported as a diagnostic only.

## 4. Human label (fixed in advance)

From `human_annotations_sentence.json`:
- **Sentence-level error:** a sentence has an error if at least 2 of its 3 annotators gave any label other than `NoE`.
- **Faithful summary (primary):** no sentence has an error.
- **Faithful summary (sensitivity):** every annotator gave `NoE` on every sentence.
- **Cross-check:** the summary-level `Factuality` field in `human_annotations.json` equals 1.0 exactly when the primary label is faithful. Any mismatch is reported, and the primary rule stands.

The faithful and erroneous counts depend only on human labels, so they are computed and committed before any judge call.

### 4a. Labels as built (committed before any judge call)

`python scripts/cnndm_human_eval.py build`, FRANK commit `80a88fb1`, file hashes pinned in the script.
- **Size:** 1,250 CNN/DM summaries over 250 articles, with 3 annotators on every sentence. The FRANK split is 875 test and 375 validation.
- **Primary (majority) label:** 698 faithful, 552 error.
- **Sensitivity (unanimous) label:** 348 faithful.

| System | Faithful | Error |
|---|---:|---:|
| bart | 198 | 52 |
| bert_sum | 175 | 75 |
| bus | 89 | 161 |
| pgn | 182 | 68 |
| s2s | 54 | 196 |

**Cross-check with FRANK's `Factuality` field.** It disagrees with the primary label on 46 summaries (3.7%):
- 40 have Factuality 1.0 but a majority-error sentence;
- 6 go the other way.

The flagged sentences mix error categories, so FRANK's score appears to need agreement on the category, not just on the presence of an error. That is an inference; FRANK's README does not state its rule. As fixed in §4, the primary rule stands.

**Added after the build, before any judge call:** analysis also reports, post hoc, the confusion against `Factuality == 1.0`. It is not part of the §6 rule.

**Second-judge sample:** 280 items, 28 in each system × label cell (seed `20261203`).

## 5. Measures

**Primary:** Jev `material_error` against the primary human label, with the full article as source, at the frozen thresholds:
- clean if `p_material_error <= 0.2`;
- error if `p_material_error >= 0.8`;
- otherwise uncertain.

Each measure is a share of all items in its label group:
- **False-fail rate:** human-faithful summaries that Jev calls error.
- **False-pass rate:** human-erroneous summaries that Jev calls clean.
- **Also reported:**
  - the uncertain share;
  - Cohen's kappa on confident decisions;
  - the AUC of `p_material_error`;
  - Spearman correlation with the FRANK `Factuality` score.

All rates get Wilson 95% intervals, reported overall, per system and per FRANK split, for both label rules.

**Secondary:**
- The same measures for the 512-token source and for the reference-blank variant.
- The full Jev pass decision, which includes `task_valid`. The annotators did not rate task validity.
- **Second judge on a stratified sample:** 28 per system and label, so 280 if every cell has 28 items. Cells with fewer items are taken whole. Seed `20261203`. Faithful summaries are oversampled, so these rates are within-label rates.
- The gold-reference side check (§3).

## 6. Decision rule (fixed in advance)

The P1.4b rule, unchanged. CNN/DM may enter semantic scoring, as a new protocol version that needs separate approval, only if both conditions hold on the primary label, with the full-article source:

1. Jev `material_error` **false-pass rate <= 2%** on human-erroneous summaries.
2. Jev `material_error` **false-fail rate <= 20%** on human-faithful summaries.

If either fails, CNN/DM does not go forward, and the report states which condition failed. Uncertain decisions count as neither false-fail nor false-pass. The second judge and the secondary conditions are evidence for the report, not part of the rule.

**What a pass leads to:**
- A proposal to fine-tune the released NCM summarizer on CNN/DM (a T2-style job) with its own GPU and API budget.
- That proposal must also settle the input length. The released model reads 512 tokens, and the 512-token secondary result shows what that costs.

## 7. Known limits

- **Systems from 2019-2020.** FRANK's summaries come from older systems (BART, PGN, BertSum and others), not NCM. Their errors may differ from NCM's, as the WMT DA check also noted for MT systems.
- **Different error definitions.** FRANK's typology also counts grammatical and discourse errors (for example, wrong coreference) as factual errors. Our judge asks about support by the source. A judge "clean" on such a summary may be a disagreement in definition, not a judge error, so the per-category breakdown is reported.
- **Coarse labels.** Annotators label per sentence, so a long summary with one small error counts as erroneous.

## 8. Budget

These are estimates, scaled from P1.4b. CNN/DM articles are about 1.5-2 times longer than the 512-token XSum prefix.

| Part | Items (up to) | Estimate / worst case (USD) |
|---|---:|---:|
| Jev, full article | about 1,250 | 0.10 / 0.20 |
| Jev, 512-token source | about 1,250 | 0.05 / 0.10 |
| Jev, reference blank | about 1,250 | 0.10 / 0.20 |
| Jev, gold-reference side check | about 250 | 0.02 / 0.04 |
| Second judge, stratified sample | about 280 | about 2.5 / 6.0 |
| **Total** | | **about 2.8 / worst case 6.5; cap $8** |

No GPU. Every judge script first runs with `--dry-run`, and the runner refuses to start if the worst case exceeds the cap.

## 9. How to run (planned; mirrors `scripts/xsum_human_eval.py`)

```
python scripts/cnndm_human_eval.py fetch      # pinned FRANK files, hashes recorded
python scripts/cnndm_human_eval.py build      # items + human labels, committed before judging
python scripts/cnndm_human_eval.py sample
python scripts/cnndm_human_eval.py jev --which full|prefix512|blank-ref|gold --cap-usd ...
python scripts/cnndm_human_eval.py second --cap-usd ...
python scripts/cnndm_human_eval.py analyze
```

## 10. Owner decisions needed

1. Approve this check as scoped, with the §6 decision rule.
2. Approve downloading the three FRANK files (MIT licence, about 19.5 MB in total) into `.local/`.
3. Approve an $8 API cap.
