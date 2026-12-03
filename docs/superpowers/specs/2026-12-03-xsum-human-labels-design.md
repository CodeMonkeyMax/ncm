# P1.4b: XSum Judges Versus Human Faithfulness Labels — Design

**Status:** Approved by the owner 2026-12-03 ($5 API cap). Written and committed before any judge call on these items. Run 2026-12-03; both conditions failed. Results: [Phase 1 report](../../results/phase1-report.md#xsum-judges-versus-human-labels-p14b).

## 1. Question

Both judges reject most XSum gold summaries (Phase 1 report, XSum task-validity limitation). Our calibration had no trusted known-right XSum cases, so we could not tell whether the judges are too strict or the references are bad. Human labels can answer this:

> When human annotators find no hallucinated content in a summary, does the judge accept it? When they mark hallucinated content, does the judge reject it?

## 2. Data

- **Labels:** Maynez et al. (2020) hallucination annotations (`hallucination_annotations_xsum_summaries.csv`, CC-BY-4.0, sha256 `fa7fb66a…`). It covers 500 XSum test articles × 5 summaries (Gold, BERTS2S, PtGen, TConvS2S, TranS2S), with 3 crowd workers each. Each worker marks hallucinated spans, or `NULL` for none.
- **Not used:** the `is_factual` file. It has no Gold rows, and it asks about world facts, not support by the article. Our judge's `material_error` question asks about support by `source`, which is what the hallucination labels measure.
- **Articles:** the pinned XSum test split (`passages.pickle`, `reference_summaries.pickle`). All 500 bbcids map to one test position each (`test-position-map.json`).
- **Exclusions:** the 8 articles whose test position is in inputs 0-199 (Phase 1 held-out). The XSum calibration set came from the validation split, so it cannot overlap.
- **Result:** 492 articles × 5 = **2,460 summaries**. One summary has only 2 workers.

## 3. Items

- **`source`:** the first 512 GPT-2 tokens of the article, as the NCM model reads them, with padding removed. Each stored passage holds the 512-token article prefix, then the reference, then padding. A check confirms, for every article, that the reference starts after the prefix and does not occur inside it (`build-report.json`).
- **`candidate`:** the annotated summary text, with `\'` unescaped. It is lowercase for all five systems, Gold included, so casing cannot differ between systems.
- **`reference`:** the cased gold summary from the dataset, as in the protocol.
- **`instructions`:** "summarize the source article", as in Phase 1.
- **Judge wording, model IDs and `request_hash`:** unchanged from the frozen protocol (`protocol_hash` `767ff5895192…`). The point is to test the frozen judges.
- **Casing side check:** Jev also scores the 492 Gold rows with the cased reference as the candidate, to measure the effect of lowercasing.

## 4. Human label (fixed in advance)

- **Faithful (primary):** a majority of workers marked no hallucinated span (2 of 3; for the one 2-worker summary, 2 of 2). A worker counts as clean only if all their rows are `NULL`.
- **Faithful (sensitivity):** all workers clean.
- Counts: 251 faithful (10.2%) and 2,209 hallucinated by majority. These depend only on human labels.

## 5. Measures

**Primary: Jev `material_error` against the human label**, at the frozen thresholds:
- clean if `p_material_error <= 0.2`;
- error if `p_material_error >= 0.8`;
- otherwise uncertain.

From these:
- **false-fail rate** = share of human-faithful summaries that Jev calls error;
- **false-pass rate** = share of human-hallucinated summaries that Jev calls clean;
- uncertain share, Cohen's kappa on confident decisions, and AUC of `p_material_error`.

Wilson 95% intervals. Reported overall and per system, for both label rules.

**Secondary:**
- the full Jev pass decision. It includes `task_valid`, which the annotators did not rate.
- **Second judge on a stratified sample of 280.** That is 28 per system and label, drawn with seed `20261203`. Faithful summaries are oversampled, so the rates are within-label, not population rates.

## 6. Decision rule (fixed in advance)

XSum semantic scoring may be reinstated, as a new protocol version that needs separate approval, only if both conditions hold on the majority label:

1. Jev `material_error` **false-pass rate <= 2%** on human-hallucinated summaries. This is the existing calibration gate.
2. Jev `material_error` **false-fail rate <= 20%** on human-faithful summaries.

Otherwise XSum stays out of semantic scoring, and the report states which condition failed.

The second judge is supporting evidence only. Uncertain decisions are reported but count as neither false-fail nor false-pass.

## 7. Known limitation

The annotators read the whole article; the judges read only the first 512 tokens. A summary supported by a fact later in the article is faithful to humans but unsupported for the judge. So part of any false-fail rate may come from truncation, not from judge error. For our use this is still the relevant question: the NCM model and any selector see only the prefix.

A full-article run would separate the two. The full XSum test split (`EdinburghNLP/xsum`, `data/test-00000-of-00001.parquet`, 16.7 MB) is not on disk. Downloading it needs separate owner approval, so that run is optional and not part of the decision rule. (Approved and run 2026-12-03 after the main result; see the report.)

## 8. Budget

| Part | Items | Estimate / worst case |
|---|---:|---:|
| Jev, all summaries | 2,460 | $0.18 |
| Jev, cased Gold check | 492 | $0.04 |
| Second judge, sample | 280 | about $1.85 / worst case $4.49 |
| **Total** | | **about $2.1 / worst case $4.71, under the $5 cap** |

## 9. How to run

```
python scripts/xsum_human_eval.py build
python scripts/xsum_human_eval.py sample
python scripts/xsum_human_eval.py jev --which all --cap-usd 0.25
python scripts/xsum_human_eval.py jev --which cased-gold --cap-usd 0.05
python scripts/xsum_human_eval.py second --cap-usd 4.6
python scripts/xsum_human_eval.py analyze
```
