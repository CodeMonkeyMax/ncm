# Design: Jev semantic evaluation (P1.4a)

**Date:** 2026-12-02
**Status:** Draft for approval
**Parent documents:** [semantic-evaluation.md](../../semantic-evaluation.md) (protocol and safeguards), [implementation-phases-0-1.md](../../implementation-phases-0-1.md) (P1.4a), [phase1-report.md](../../results/phase1-report.md) (the saved candidate pools)

## 1. Intent

Phase 1 produced nested K=64 candidate pools for 200 held-out inputs each of XSum and WMT14 (12,800 candidates per task). Reference metrics (ROUGE, BLEU, chrF) show large Oracle@K gains, but they reward wording overlap with one reference. Hypothesis H4 says these metrics undercount correct alternative outputs.

This work scores saved candidates with Jev (TypeSafe's judge model) to estimate semantic correctness. A second judge model checks Jev where it is uncertain and audits a sample of its confident verdicts. The project owner reviews only the cases where the two judges confidently disagree. The result is a set of separate, clearly labeled curves, not one "true" pass rate.

## 2. Goals, non-goals, anti-goals

**Goals**
- Calibrate Jev thresholds on synthetic cases whose correct answer is known by construction, then freeze the protocol before any held-out scoring.
- Score a pilot subset of held-out XSum and WMT14 candidates with Jev, and resolve or audit Jev's verdicts with a second judge.
- Give the owner a small, blind review queue of confident Jev/second-judge disagreements.
- Report reference-metric, Jev-scored, and judge-resolved pass-within-K curves side by side, with Jev/second-judge disagreement rates and measured judge spend.

**Non-goals**
- Sudoku. Its deterministic checker remains the authority.
- Large-scale human labeling. The owner does not label calibration data.
- Using any judge to select outputs or change generation. All scoring is offline and reference-aware.
- Phase 2 reference-free selection.

**Anti-goals (failure even if the code works)**
- Presenting Jev passes, second-judge passes, or their agreement as verified correctness.
- Thresholds or question wording tuned on held-out data.
- A rising Jev-pass curve reported without the false-pass analysis beside it.
- Held-out sources, references, candidates, or judge outputs committed to Git or published outside the two judge APIs.
- Judge calls without an approved spend cap for that stage.

## 3. Constraints

- Inputs are the existing run directories. Do not modify `candidates.jsonl`, `contexts.jsonl`, `references.jsonl`, or Phase 1 analysis files. Write all new records to new `runs/p14-*` directories (ignored by Git).
- XSum sources exist only as `source_token_ids` (GPT-2 tokens, truncated to 512). Decode them with the pinned `gpt2` tokenizer revision in `configs/phase0/artifacts.json`. The judges see the same truncated article the model saw. WMT14 contexts already hold `source_text` (German).
- Calibration uses only development data: the references in `p12-xsum-t0p7-k100-v1` and `p12-wmt14-t0p7-k100-v1` (50 inputs per task) and their source contexts.
- Jev credentials come from the `TYPESAFE_API_KEY` user environment variable. Second-judge credentials come from the standard Anthropic credential chain (`ANTHROPIC_API_KEY` or an `ant auth login` profile).
- Every judge call is cached by `(candidate_id or case_id, judge, protocol_hash)`. A rerun never repeats a successful call. A failed call is recorded as an error and never as a "no".
- Follow the repository's conventions: flat Python scripts under `scripts/`, plain JSON and JSONL files, `unittest` tests under `tests/`, and atomic writes.

## 4. Approaches considered

| Approach | What it gives | Why it was or was not chosen |
|---|---|---|
| A. Synthetic calibration only | False-pass rates on known-wrong cases. Cheap; no new dependencies. | Cannot test whether Jev is right about reworded but correct candidates, which is the core of H4. Kept as the calibration step. |
| B. A plus a second judge on real development candidates | Agreement rates between judges on real outputs. | Agreement is not ground truth. Combined into the chosen approach. |
| C. Jev with default thresholds, no calibration | Fastest | Breaks the calibration gate in semantic-evaluation.md. Rejected. |
| Owner labels calibration data | Most credible labels | The owner declined: too much time. |
| Owner reviews all uncertain Jev items | Resolves every uncertain item | Too many items: at 5% uncertain, about 1,300 reviews over the full pools. Rejected. |
| **Chosen: A + second judge on uncertain items and a confident-verdict audit + owner review of confident disagreements** | Calibrated Jev, uncertainty resolved at low cost, a measured confident-error rate, and a small human check | Chosen by the owner. |

## 5. Design

### 5.1 Questions and decision logic

All question wording, criteria, model identifiers, and thresholds live in one module. Its content hash is the `protocol_hash`.

Jev receives one request per candidate. The state holds `task`, `instructions` (the task constraint), `source`, `reference`, and `candidate` as named fields. It asks three Noul questions:

1. **Equivalence:** Does `candidate` keep the materially relevant meaning of `reference`?
2. **Task validity:** Is `candidate` a correct and adequate summary of `source` (XSum) or translation of `source` (WMT14)? Legitimate alternatives count.
3. **Material error:** Does `candidate` state something that `source` contradicts or does not support, or change a number, entity, negation, or causal direction?

Each question's `true` and `false` criteria are written as concrete situations, per TypeSafe guidance. Code makes the decision; Jev makes no decisions.

| `p_task_valid` | `p_material_error` | Decision |
|---|---|---|
| ≥ high | ≤ low | pass |
| ≤ low | any | fail |
| any | ≥ high | fail |
| all other combinations | | uncertain |

`high` and `low` start at 0.7 and 0.3 and are set by calibration (§5.2). Equivalence does not enter the decision. It produces its own reference-equivalence curve.

### 5.2 Synthetic calibration

From the 50 development references per task, code builds:

- **Known-wrong cases:** the reference with one fault inserted. Fault types are a changed number, a flipped negation, an entity swapped in from another reference, a sentence borrowed from another article, and the final clause dropped. Each case keeps its fault type, and must differ textually from the reference.
- **Known-right cases (for equivalence):** the reference itself and copies with harmless changes such as punctuation or casing.

Perturbations are rule-based and deterministic from a recorded seed, so labels are known by construction. A rule that cannot apply to a reference is skipped and logged; no LLM writes perturbations.

**Known limitation:** XSum references are often not fully supported by their source articles. So the reference cannot serve as a known-right case for *task validity* on XSum. Calibration therefore measures false passes (known-wrong cases passed) reliably, but measures false fails for XSum task validity only weakly. The report must say so.

Calibration outputs, per task and fault type: the false-pass rate across a threshold grid, and the equivalence accuracy on known-right cases. Choose `high` and `low` to keep the false-pass rate on known-wrong cases low while keeping the uncertain band usable. Then record and freeze the thresholds, the question wording, the resolved Jev model version, and the `protocol_hash`. Any later change creates a new protocol version, and held-out results must be recomputed under it.

WMT14 sources are German. Calibration reports Jev's WMT14 results separately, and checks the TypeSafe jaggedness page for known non-English weaknesses before freezing.

Before freezing, run one check on a few cases: send the three questions in one request and again as three separate requests, and confirm the answers match. This replaces the combined-versus-separate comparison planned in semantic-evaluation.md, because TypeSafe documents that questions in one request are answered independently.

### 5.3 Pilot scoring with Jev

- **Pilot subset:** held-out inputs 0–24 per task, all 64 candidates each (1,600 candidates per task, 3,200 in total). Using whole pools keeps every K prefix complete for pass-within-K.
- Each candidate produces one Jev record: `candidate_id`, `task`, `input_id`, `candidate_rank`, `judge_model_resolved`, `protocol_hash`, `p_equivalent`, `p_task_valid`, `p_material_error`, `decision`, the exact request payload (or its hash plus the path of the stored payload), usage, latency, and retry and error status.
- Candidates with a `generation_error` are not sent. They are recorded as fail with reason `generation_error`.
- Exact duplicate candidate texts within one input reuse a single judge call. The record notes the reuse.
- Expanding to all 200 inputs needs a separately approved spend cap after the pilot report.

### 5.4 Second judge

- **Model:** `claude-opus-5-5`, called through the Anthropic Python SDK. Sent through the Message Batches API because the work is offline (half price). Effort is set explicitly to `medium`, with structured output via `output_config.format`.
- **Input:** the same state and the same three questions, worded for an LLM. It returns a categorical verdict per question (`yes`, `no`, `unsure`), plus a one-sentence reason for each.
- **Decision:** pass if task-valid is `yes` and material-error is `no`. Fail if task-valid is `no` or material-error is `yes`. Uncertain otherwise.
- **Calibration too (designer's call):** the second judge also scores the synthetic calibration set, so its own false-pass rate by fault type is measured on the same cases as Jev's. Without this, its reliability would be unknown.
- **Groups it scores:**
  1. **All Jev-uncertain candidates in the pilot.** A confident second-judge verdict resolves the item as `resolved_by: second_judge`. Otherwise the item stays uncertain.
  2. **An audit sample of about 100 confident Jev verdicts per task,** drawn with a recorded seed: about 50 confident passes whose lexical score is in the lower half within their input (the cases behind H4; lexical score means per-candidate ROUGE-L for XSum and sentence chrF for WMT14, as in `analyze_phase1.py`), 25 other confident passes, and 25 confident fails. Store sampling weights. Disagreement rates must be reweighted to the full confident population before reporting.
- The second judge never overrides a confident Jev verdict in the curves. Audit disagreements feed only the disagreement rates and the review queue.

### 5.5 Owner review

- **Queue:** audit-sample items where Jev and the second judge are both confident and disagree. If more than 30 qualify per task, take a random sample of 30 with a recorded seed, and report the rest as unreviewed disagreements.
- **Blind review:** the page shows the task, the source, the reference, and the candidate. It does not show either judge's verdict before the owner records one. Choices are "correct", "has an error", and "can't tell", plus an optional note.
- **Local only.** The review page runs on the owner's machine and is not published, because it shows held-out data. Verdicts go to append-only JSONL under `runs/p14-*`, keyed by `candidate_id`, with a timestamp.
- **Use of review verdicts:** they estimate which judge was right on confident disagreements. They also adjust that judge's confident-error estimate, with the small sample size stated.

### 5.6 Analysis and report

For each task and K in {1, 4, 16, 64}, computed over the pilot inputs with input-level bootstrap intervals (matching `analyze_phase1.py`):

1. Reference-metric Oracle@K (existing, recomputed on the pilot inputs).
2. Jev-scored pass-within-K. Uncertain items do not count as passes. The share of pools that contain an uncertain item is reported.
3. Judge-resolved pass-within-K: Jev, with uncertain items resolved by the second judge where it was confident.
4. Reference-equivalence pass-within-K from `p_equivalent`.
5. Next to the curves: the synthetic false-pass rates by fault type, the reweighted Jev/second-judge disagreement rate on confident verdicts, and the owner's review outcomes.
6. Pool-level false-pass sensitivity: how pass-within-K changes when thresholds move one grid step.
7. Spend: requests, tokens, latency, and dollar cost per judge and per stage.

Results go into a semantic appendix to `phase1-report.md` with labels "Jev-scored", "judge-resolved", and "owner-reviewed". The word "verified" is reserved for Sudoku's deterministic checker.

### 5.7 Spend gates

Each stage asks for an approved cap before its first call: (1) Jev calibration, (2) Jev pilot, (3) second-judge pilot, (4) any expansion. Before each stage, a dry run counts requests and estimates tokens. A rough estimate for stage 3: about 850 second-judge items at about 1,500 input and 500 output tokens each, at batch prices, is under $10. Jev's price is taken from the live TypeSafe documentation at the start of stage 1, not assumed. Runs stop when they reach the cap.

## 6. Left to the builder

- Script names and the split into modules, within the conventions in §3.
- The exact Jev request syntax and SDK. Check against the live TypeSafe docs and OpenAPI spec, and install the SDK into `.local/venv` and the requirements lock.
- The second judge's prompt wording and output schema, kept in the same question module.
- Rate limiting, retries, and batch polling.
- How the local review page saves verdicts (a small local server or a CLI), within §5.5.
- The threshold grid and the tie-break rule for choosing thresholds, documented in the calibration record.
- Tests: perturbation determinism and label correctness, decision-table coverage including every boundary, cache hits that never repeat calls, a failed call never recorded as "no", reweighting arithmetic, and that no reference text appears in anything sent to generation.
