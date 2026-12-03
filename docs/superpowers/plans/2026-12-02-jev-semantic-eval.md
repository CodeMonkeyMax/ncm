# Jev Semantic Evaluation (P1.4a) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score saved Phase 1 XSum and WMT14 candidates with Jev, check Jev with a second judge (Claude Opus 5.5), give the owner a small blind review queue, and report separate, clearly labeled semantic pass-within-K curves.

**Architecture:** Flat Python scripts under `scripts/`, matching the repo. One module holds all question wording, model IDs and decision rules. A loader turns frozen run directories into judge items. Two judge scripts (Jev synchronous, Opus 5.5 through the Batches API) share an append-only cache and a spend meter. Calibration, audit sampling, owner review and analysis are separate scripts that read and write JSONL under `runs/p14-*`.

**Tech Stack:** Python 3.12 in `.local/venv`, `typesafe-sdk` (Jev), `anthropic` (Opus 5.5 Batches API), existing `transformers` (GPT-2 decode), `sacrebleu` and `rouge_score` via `scripts/metrics.py` and `scripts/analyze_phase1.py`, `unittest`.

**Spec:** [docs/superpowers/specs/2026-12-02-jev-semantic-eval-design.md](../specs/2026-12-02-jev-semantic-eval-design.md). Executors read the spec and this plan together.

## Global Constraints

- Never modify existing `runs/p12-*` or `runs/p13-*` files. Write new data only under `runs/p14-*` (Git-ignored). The only committed data file is the frozen protocol, `configs/phase1/semantic-protocol.json`, which holds no held-out text.
- Never commit or publish held-out sources, references, candidates, judge payloads or judge outputs.
- Jev model: pin `jev-1.14.0` in every request (not `jev-latest`). Record `response.model` from every response.
- Second judge: `claude-opus-5-5` through `client.messages.batches`, `output_config={"effort": "medium", "format": {"type": "json_schema", ...}}`, `max_tokens=4000`. Omit `thinking`; it is always on for this model. `fallbacks` cannot be used in batches, so a `refusal` stop reason is recorded as an error.
- Prices for the spend meter: Jev $0.042 per million input tokens, output free. Opus 5.5 batch $2.00 per million input, $10.00 per million output.
- Every stage that calls an API requires `--cap-usd` and supports `--dry-run`. Without an owner-approved cap, an executor stops and asks.
- A failed judge call is recorded with `error` set and `decision: null`. It is never counted as "no", fail or pass.
- Decision table (spec §5.1): pass if `p_task_valid >= high` and `p_material_error <= low`. Fail if `p_task_valid <= low` or `p_material_error >= high`. Otherwise uncertain. Pass is checked first.
- Pilot: held-out input IDs 0–24, all 64 candidates, from `runs/p13-xsum-test200-k64-v1` and `runs/p13-wmt14-test200-k64-v1`.
- Calibration data: `runs/p12-xsum-t0p7-k100-v1` and `runs/p12-wmt14-t0p7-k100-v1` references and contexts (50 inputs per task).
- XSum source = `source_token_ids` decoded with the pinned `gpt2` tokenizer (`configs/phase0/artifacts.json` → `development_datasets[task=xsum].tokenizer`), loaded with `local_files_only=True`, `skip_special_tokens=True`.
- Tests run with `.local/venv/Scripts/python.exe -m unittest discover -s tests -p "<file>" -v`. Test files insert `scripts/` into `sys.path` like `tests/test_metrics.py`.
- Atomic writes for JSON files (`write_json` pattern in `scripts/analyze_phase1.py`). JSONL caches and verdict logs are append-only, with one flush per record.

## Review Focus

1. **A run interrupted mid-stage** (Ctrl-C, 429 storm, laptop sleep): the rerun skips every cached success, retries cached errors, and never sends a duplicate successful call. Test in Task 4.
2. **The spend cap is reached partway**: Jev stops before the call that would exceed the cap. The second judge refuses to submit a batch whose worst-case cost exceeds the remaining cap. Both print what is left undone. Tests in Tasks 4 and 6.
3. **A probability exactly on a threshold** (0.7 or 0.3): it follows the `>=` / `<=` table, and a candidate with both high validity and high error is a fail. Test in Task 1.
4. **A candidate with `generation_error` or empty text**: it is not sent to any judge and is recorded as fail with reason `generation_error`, so it still counts in its K prefix. Test in Task 2.
5. **A second-judge result that is errored, expired, refused, or has unparseable JSON**: it is recorded as an error, the item stays uncertain, and a rerun resubmits only those items. Test in Task 6.

---

### Task 1: Install dependencies and write the protocol module

**Files:**
- Modify: `configs/phase0/requirements-lock.txt` (add `typesafe-sdk==<installed>` and `anthropic==<installed>`)
- Create: `scripts/semantic_protocol.py`
- Test: `tests/test_semantic_protocol.py`

**Interfaces:**
- Produces:
  - `JEV_MODEL = "jev-1.14.0"`, `SECOND_MODEL = "claude-opus-5-5"`, `DEFAULT_HIGH = 0.7`, `DEFAULT_LOW = 0.3`
  - `jev_questions(task: str) -> dict[str, typesafe_sdk.Noul]` with keys `"equivalent"`, `"task_valid"`, `"material_error"`
  - `jev_state(item: dict) -> dict` with keys `task`, `instructions`, `source`, `reference`, `candidate`
  - `second_judge_messages(item: dict) -> list[dict]` and `SECOND_JUDGE_SCHEMA: dict`. The schema has properties `equivalent`, `task_valid`, `material_error`, each an object `{"answer": "yes"|"no"|"unsure", "reason": str}`, with `additionalProperties: False`.
  - `request_hash(judge: str, task: str) -> str`: sha256 of the canonical JSON (`sort_keys=True`) of everything sent except the item: model, question wording and criteria (or the prompt template and schema). It does not include thresholds. This is the cache key.
  - `protocol_hash(high: float, low: float) -> str`: sha256 of both tasks' request hashes for both judges, plus `high` and `low`.
  - `decide_jev(p_task_valid: float, p_material_error: float, high: float, low: float) -> str` returning `"pass"`, `"fail"` or `"uncertain"`
  - `decide_second(answers: dict) -> str` returning `"pass"`, `"fail"` or `"uncertain"` (spec §5.4)

- [ ] **Step 1: Install packages and pin them**

Run: `.local/venv/Scripts/python.exe -m pip install typesafe-sdk anthropic`, then `.local/venv/Scripts/python.exe -m pip show typesafe-sdk anthropic`. Add both `name==version` lines to `configs/phase0/requirements-lock.txt`, in alphabetical order.
Expected: both import cleanly: `python -c "import typesafe_sdk, anthropic"` exits 0.

- [ ] **Step 2: Write the failing tests**

```python
class DecisionTests(unittest.TestCase):
    def test_jev_boundaries_follow_inclusive_table(self):
        self.assertEqual(decide_jev(0.7, 0.3, 0.7, 0.3), "pass")
        self.assertEqual(decide_jev(0.3, 0.1, 0.7, 0.3), "fail")
        self.assertEqual(decide_jev(0.9, 0.7, 0.7, 0.3), "fail")   # valid but erroneous
        self.assertEqual(decide_jev(0.69, 0.1, 0.7, 0.3), "uncertain")
        self.assertEqual(decide_jev(0.9, 0.31, 0.7, 0.3), "uncertain")

    def test_second_judge_decisions(self):
        a = lambda v, e: {"task_valid": {"answer": v}, "material_error": {"answer": e},
                          "equivalent": {"answer": "yes"}}
        self.assertEqual(decide_second(a("yes", "no")), "pass")
        self.assertEqual(decide_second(a("no", "no")), "fail")
        self.assertEqual(decide_second(a("yes", "yes")), "fail")
        self.assertEqual(decide_second(a("unsure", "no")), "uncertain")
        self.assertEqual(decide_second(a("yes", "unsure")), "uncertain")

class HashTests(unittest.TestCase):
    def test_request_hash_ignores_thresholds_protocol_hash_does_not(self):
        self.assertEqual(request_hash("jev", "xsum"), request_hash("jev", "xsum"))
        self.assertNotEqual(request_hash("jev", "xsum"), request_hash("jev", "wmt14"))
        self.assertNotEqual(protocol_hash(0.7, 0.3), protocol_hash(0.8, 0.3))

    def test_questions_have_criteria_and_fixed_ids(self):
        questions = jev_questions("xsum")
        self.assertEqual(set(questions), {"equivalent", "task_valid", "material_error"})
        for noul in questions.values():
            self.assertTrue(noul.criteria.true and noul.criteria.false)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.local/venv/Scripts/python.exe -m unittest discover -s tests -p "test_semantic_protocol.py" -v`
Expected: ImportError for `semantic_protocol`.

- [ ] **Step 4: Implement `scripts/semantic_protocol.py`**

Question wording follows spec §5.1. Each question refers to state fields by path in backticks, for example `` `candidate` `` and `` `source` ``. XSum task validity says "summary", WMT14 says "English translation of the German `source`". Write each `false` criterion as a concrete situation (TypeSafe guidance), for example "`candidate` states only facts found in `source`". `instructions` in the state comes from `contexts.jsonl` → `constraints`. The second-judge prompt asks the same three questions, defines `unsure`, and asks for one sentence per reason.

- [ ] **Step 5: Run tests to verify they pass**

Same command. Expected: all tests in the file pass.

- [ ] **Step 6: Commit**

```bash
git add configs/phase0/requirements-lock.txt scripts/semantic_protocol.py tests/test_semantic_protocol.py
git commit -m "P1.4a: Add semantic judge protocol and decision rules"
```

---

### Task 2: Load judge items from frozen runs

**Files:**
- Create: `scripts/semantic_inputs.py`
- Test: `tests/test_semantic_inputs.py`

**Interfaces:**
- Consumes: `metrics.read_jsonl`, `metrics.validate_records`, `analyze_phase1.digest`
- Produces:
  - `load_judge_items(run_dir: Path, input_ids: range | list[int], decode: Callable[[list[int]], str]) -> list[dict]`. Each item has `item_id` (= `candidate_id`), `task`, `input_id`, `candidate_rank`, `instructions`, `source`, `reference`, `candidate`, `skip_reason` (`None` or `"generation_error"`), and `dedupe_key` (sha256 of task + input_id + candidate text).
  - `gpt2_decoder() -> Callable[[list[int]], str]`, loading the pinned tokenizer offline
  - `verify_frozen(run_dir: Path) -> None`: raises `ValueError` if `digest(candidates.jsonl)` differs from `phase1-analysis.json["candidate_sha256"]` (p13 runs) or from the manifest-recorded hash (p12 runs, if present)

- [ ] **Step 1: Write the failing tests**

Build a temporary run directory with two inputs × two candidates, using the record shapes in `runs/p13-*` (see `candidate_id`, `generation_error`, `constraints`, `source_token_ids` / `source_text`).

```python
def test_xsum_items_decode_source_and_join_reference(self):
    items = load_judge_items(run, [0], decode=lambda ids: "DECODED " + ",".join(map(str, ids)))
    self.assertEqual(items[0]["source"], "DECODED 1,2,3")
    self.assertEqual(items[0]["reference"], "ref zero")
    self.assertEqual([i["candidate_rank"] for i in items], [0, 1])

def test_generation_error_is_kept_and_marked(self):
    items = load_judge_items(run_with_error, [0], decode=str)
    self.assertEqual(items[1]["skip_reason"], "generation_error")

def test_identical_texts_share_dedupe_key_only_within_input(self): ...

def test_input_id_filter_excludes_other_inputs(self): ...

def test_verify_frozen_rejects_changed_candidates(self):
    (run / "candidates.jsonl").write_text(... + "tampered", encoding="utf-8")
    with self.assertRaises(ValueError):
        verify_frozen(run)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.local/venv/Scripts/python.exe -m unittest discover -s tests -p "test_semantic_inputs.py" -v`. Expected: ImportError.

- [ ] **Step 3: Implement `scripts/semantic_inputs.py`**

For WMT14, `source` = `context["source_text"]`. A candidate with a non-empty `generation_error` or empty `text` gets `skip_reason="generation_error"`.

- [ ] **Step 4: Run the tests to verify they pass.** Same command; all pass.

- [ ] **Step 5: Smoke-check on real data (no API)**

Run: `.local/venv/Scripts/python.exe -c "import sys; sys.path.insert(0,'scripts'); from pathlib import Path; from semantic_inputs import *; r=Path('runs/p13-xsum-test200-k64-v1'); verify_frozen(r); items=load_judge_items(r, range(25), gpt2_decoder()); print(len(items), sum(i['skip_reason'] is not None for i in items), len({i['dedupe_key'] for i in items}))"`
Expected: `1600`, a small skip count (0 or 1), and the number of unique texts printed. Read one decoded source and confirm it is readable English.

- [ ] **Step 6: Commit** `scripts/semantic_inputs.py` and its test. Message: `P1.4a: Load judge items from frozen candidate runs`.

---

### Task 3: Build the synthetic calibration set

**Files:**
- Create: `scripts/build_calibration_set.py`
- Test: `tests/test_calibration_set.py`

**Interfaces:**
- Consumes: `semantic_inputs.gpt2_decoder`, `metrics.read_jsonl`
- Produces:
  - `FAULT_TYPES = ("number_change", "negation_flip", "entity_swap", "borrowed_sentence", "dropped_clause")`
  - `make_cases(task: str, rows: list[dict], seed: int) -> list[dict]`. `rows` hold `input_id`, `source` and `reference`. Each case has `item_id` (`f"{task}:calib:{input_id}:{kind}:{fault_type}"`), `task`, `input_id`, `kind` (`"known_wrong"` or `"known_right"`), `fault_type` (or `"identity"` / `"surface"` for known-right), `instructions`, `source`, `reference`, `candidate`, `skip_reason=None`.
  - CLI: `python scripts/build_calibration_set.py --seed 20261202 --out runs/p14-calibration-set-v1`. Writes `cases.jsonl` and `manifest.json` (seed, source run hashes, counts per task/kind/fault_type, skipped rules per input).

- [ ] **Step 1: Write the failing tests**

```python
def test_cases_are_deterministic(self):
    self.assertEqual(make_cases("xsum", ROWS, 7), make_cases("xsum", ROWS, 7))

def test_known_wrong_differs_from_reference(self):
    for case in make_cases("xsum", ROWS, 7):
        if case["kind"] == "known_wrong":
            self.assertNotEqual(case["candidate"], case["reference"])

def test_number_change_changes_a_number(self):
    row = {"input_id": 0, "source": "s", "reference": "Sales rose 12% in 2015."}
    case = [c for c in make_cases("xsum", [row, OTHER], 7) if c["fault_type"] == "number_change"][0]
    self.assertNotEqual(re.findall(r"\d+", case["candidate"]), ["12", "2015"])

def test_negation_flip_on_sentence_without_negation_adds_not(self): ...
def test_entity_swap_uses_entity_from_another_reference(self): ...
def test_inapplicable_rule_is_skipped_not_faked(self):
    row = {"input_id": 0, "source": "s", "reference": "no numbers here"}
    self.assertNotIn("number_change", {c["fault_type"] for c in make_cases("xsum", [row, OTHER], 7)})

def test_known_right_includes_identity_and_surface(self): ...
```

- [ ] **Step 2: Run the tests to verify they fail.** ImportError expected.

- [ ] **Step 3: Implement the rules**

Rules, all deterministic from `random.Random(seed + input_id)`:
- `number_change`: replace one digit run with a different value (add 1–9; for a 4-digit year, add or subtract 1–5).
- `negation_flip`: remove the first `not`/`n't`/`never` (or `nicht`/`kein` is not needed; references are English), else insert `not` after the first auxiliary (`is|are|was|were|has|have|had|will|would|can|could`). Skip if neither applies.
- `entity_swap`: replace the first capitalized non-initial token run with one from another reference that does not occur in this source.
- `borrowed_sentence`: append the first sentence of another row's reference.
- `dropped_clause`: remove the text after the last comma. Skip if the reference has no comma or if the remainder is under 5 words.
- `surface`: change only casing of the first word and the final punctuation.

- [ ] **Step 4: Run the tests to verify they pass.**

- [ ] **Step 5: Build the real set and inspect it**

Run the CLI. Expected: `manifest.json` counts about 50 inputs × up to 7 cases per task. Print 10 random known-wrong cases and confirm by eye that each is wrong and still readable.

- [ ] **Step 6: Commit** the script and test. Message: `P1.4a: Build deterministic synthetic calibration cases`.

---

### Task 4: Judge cache and spend meter

**Files:**
- Create: `scripts/judge_cache.py`
- Test: `tests/test_judge_cache.py`

**Interfaces:**
- Produces:
  - `class JudgeCache(path: Path)`: `.get(item_id: str, judge: str, request_hash: str) -> dict | None` returns the latest successful record only. `.put(record: dict) -> None` appends one JSON line and flushes. `.errors() -> list[dict]` returns the latest record per key where that record is an error.
  - `class SpendMeter(cap_usd: float, spent_usd: float = 0.0)`: `.can_afford(estimate_usd: float) -> bool`, `.add(actual_usd: float) -> None`, `.remaining -> float`
  - `class SpendCapReached(RuntimeError)`
  - `jev_cost(input_tokens: int) -> float` and `second_cost(input_tokens: int, output_tokens: int) -> float`, using the Global Constraints prices
  - `spent_from_cache(cache: JudgeCache) -> float`: sum of recorded `cost_usd`, so a resumed run starts with its prior spend

- [ ] **Step 1: Write the failing tests**

```python
def test_error_record_is_not_returned_as_answer(self):
    cache.put({"item_id": "a", "judge": "jev", "request_hash": "h", "error": "429", "decision": None, "cost_usd": 0})
    self.assertIsNone(cache.get("a", "jev", "h"))
    self.assertEqual(len(cache.errors()), 1)

def test_success_after_error_wins_and_survives_reload(self):
    ...; self.assertEqual(JudgeCache(path).get("a", "jev", "h")["decision"], "pass")

def test_different_request_hash_misses(self): ...

def test_meter_blocks_estimate_over_remaining(self):
    meter = SpendMeter(1.0, spent_usd=0.9)
    self.assertFalse(meter.can_afford(0.2))
    self.assertTrue(meter.can_afford(0.1))

def test_resumed_meter_counts_prior_spend(self): ...

def test_truncated_last_line_is_ignored_with_warning(self):
    # simulate a crash mid-write: the last line is partial JSON
    ...
```

- [ ] **Step 2: Run the tests to verify they fail.**
- [ ] **Step 3: Implement `scripts/judge_cache.py`.**
- [ ] **Step 4: Run the tests to verify they pass.**
- [ ] **Step 5: Commit.** Message: `P1.4a: Add append-only judge cache and spend meter`.

---

### Task 5: Jev scorer

**Files:**
- Create: `scripts/judge_jev.py`
- Test: `tests/test_judge_jev.py`

**Interfaces:**
- Consumes: Task 1 (`jev_questions`, `jev_state`, `request_hash`, `JEV_MODEL`), Task 2 items or Task 3 cases (same item shape), Task 4 cache and meter
- Produces:
  - `score_with_jev(items: list[dict], client, cache: JudgeCache, meter: SpendMeter) -> list[dict]`. `client` has `.system_one(state=, questions=, model=)`, so tests pass a fake. Returns one record per item: `item_id`, `task`, `input_id`, `candidate_rank` (if present), `judge="jev"`, `request_hash`, `judge_model_resolved`, `p_equivalent`, `p_task_valid`, `p_material_error`, `input_tokens`, `cost_usd`, `latency_s`, `request_id`, `reused_from` (item_id or None), `skip_reason`, `error`, `payload_path`. **No `decision` field.** Decisions are applied later with frozen thresholds.
  - Skipped items get a record with `skip_reason` and no call.
  - Items with a `dedupe_key` that is already scored get a copied record with `reused_from` set and `cost_usd=0`.
  - Before each call: estimate cost as `len(json.dumps(state)) / 3` tokens. If `not meter.can_afford(estimate)`, raise `SpendCapReached` after flushing.
  - On `TypeSafeAPIError`, `TypeSafeAPIConnectionError` or `TypeSafeAPITimeoutError` after the SDK's own retries: write an error record and continue.
  - CLI: `python scripts/judge_jev.py --items {calibration,pilot} --task {xsum,wmt14,both} --out runs/p14-jev-<stage>-v1 --cap-usd X [--dry-run]`. The dry run prints the item count, unique-text count, cached count and estimated cost, then exits without network calls. `calibration` reads `runs/p14-calibration-set-v1/cases.jsonl`. `pilot` uses Task 2 with inputs 0–24. Request payloads go to `<out>/payloads/<item_id>.json`.

- [ ] **Step 1: Write the failing tests** with a fake client that returns objects shaped like the SDK response (`.model`, `.answers[id].noul`, `.usage.input_tokens`, `.request_id`):

```python
def test_records_probabilities_and_resolved_model(self): ...
def test_cached_item_is_not_resent(self):
    score_with_jev(items, fake, cache, meter); score_with_jev(items, fake, cache, meter)
    self.assertEqual(fake.calls, len(items))
def test_api_error_recorded_then_retried_on_rerun(self): ...
def test_skip_reason_items_never_call(self): ...
def test_duplicate_text_reuses_record(self): ...
def test_cap_stops_before_overspend(self):
    with self.assertRaises(SpendCapReached):
        score_with_jev(items, fake, cache, SpendMeter(cap_usd=0.0))
    self.assertEqual(fake.calls, 0)
```

- [ ] **Step 2: Run the tests to verify they fail.**
- [ ] **Step 3: Implement `scripts/judge_jev.py`.**
- [ ] **Step 4: Run the tests to verify they pass.**
- [ ] **Step 5: Live probe (needs `TYPESAFE_API_KEY`; owner approval for about $0.01)**

Stop and ask the owner to approve a probe cap of $0.05. Then run the calibration CLI on 6 cases (`--limit 6`; add this flag): 3 known-wrong, 1 identity and 1 surface for XSum, plus 1 WMT14 case. Read every answer. Also send one case with the three questions split into three requests (`--split-questions`, used only by this probe), and compare probabilities. Spec §5.2 requires them to match within 0.05. Record the result in `runs/p14-jev-probe-v1/probe.json`.

- [ ] **Step 6: Commit.** Message: `P1.4a: Add cached, capped Jev scorer`.

---

### Task 6: Second-judge scorer (Batches API)

**Files:**
- Create: `scripts/judge_second.py`
- Test: `tests/test_judge_second.py`

**Interfaces:**
- Consumes: Task 1 (`second_judge_messages`, `SECOND_JUDGE_SCHEMA`, `decide_second`, `request_hash`, `SECOND_MODEL`), Task 4
- Produces:
  - `build_batch_requests(items: list[dict]) -> list[Request]`, with `custom_id` = sha256(item_id)[:60]. `custom_id` has a length limit; keep a mapping file.
  - `worst_case_cost(items) -> float`: input estimate plus `max_tokens` output, per item
  - `parse_result(result, item) -> dict`: returns a record with `item_id`, `judge="second"`, `request_hash`, `judge_model_resolved` (`message.model`), `answers` (the parsed JSON), `decision` (`decide_second`), `input_tokens`, `output_tokens`, `cost_usd`, and `error`. `error` is set for `errored`, `expired` or `canceled` results, for `stop_reason` of `refusal` or `max_tokens`, and for JSON that fails the schema keys.
  - `run_second_judge(items, client, cache, meter, poll_seconds=60) -> list[dict]`: filter out cached successes. If `not meter.can_afford(worst_case_cost(todo))`, raise `SpendCapReached` without submitting. Otherwise submit one batch, record the batch id in `<out>/batches.jsonl` before polling, poll, then parse and cache. On restart, if `batches.jsonl` has an unfinished batch id, resume polling that batch instead of submitting a new one.
  - CLI: `python scripts/judge_second.py --group {calibration,uncertain,audit} --out runs/p14-second-<stage>-v1 --cap-usd X [--dry-run]`. `uncertain` reads Jev pilot records and applies the frozen thresholds from `configs/phase1/semantic-protocol.json`. `audit` reads `runs/p14-audit-v1/sample.jsonl` (Task 8).

- [ ] **Step 1: Write the failing tests** with a fake batch client: `.messages.batches.create`, `.retrieve` and `.results`, returning objects with `.custom_id` and `.result.type`.

```python
def test_refusal_and_expired_become_errors_not_fails(self): ...
def test_invalid_json_is_error(self): ...
def test_worst_case_over_cap_submits_nothing(self): ...
def test_restart_resumes_existing_batch_instead_of_resubmitting(self): ...
def test_only_failed_items_resubmitted_on_rerun(self): ...
def test_custom_id_mapping_round_trips(self): ...
```

- [ ] **Step 2: Run the tests to verify they fail.**
- [ ] **Step 3: Implement `scripts/judge_second.py`** using `client.messages.batches.create(requests=[Request(custom_id=..., params=MessageCreateParamsNonStreaming(...))])`, as in the claude-api skill's Python batches guide. Read the text block from `result.result.message.content`.
- [ ] **Step 4: Run the tests to verify they pass.**
- [ ] **Step 5: Live probe (needs Anthropic credentials; owner-approved cap of $1).** Run `ant auth status` first. If no credential source is active, stop and ask the owner. Submit the same 6 probe cases. Read all answers and reasons.
- [ ] **Step 6: Commit.** Message: `P1.4a: Add batch second-judge scorer`.

---

### Task 7: Calibrate thresholds and freeze the protocol

**Files:**
- Create: `scripts/calibrate_thresholds.py`
- Create (output, committed): `configs/phase1/semantic-protocol.json`
- Test: `tests/test_calibrate_thresholds.py`

**Interfaces:**
- Consumes: Jev records and second-judge records for the calibration set (Tasks 5 and 6), cases (Task 3), `decide_jev`, `protocol_hash`
- Produces:
  - `GRID_HIGH = (0.6, 0.7, 0.8, 0.9)`, `GRID_LOW = (0.1, 0.2, 0.3, 0.4)`, `MAX_FALSE_PASS = 0.02`
  - `threshold_table(cases, jev_records) -> list[dict]`: per (task, high, low), the false-pass rate on known-wrong cases (overall and per fault type), the uncertain share over all cases, and equivalence accuracy on known-right cases at `p_equivalent >= high`
  - `choose_thresholds(table) -> tuple[float, float] | None`: among pairs where every task's known-wrong false-pass rate ≤ `MAX_FALSE_PASS`, choose the one with the smallest uncertain share pooled across tasks. Break ties by higher `high`, then lower `low`. Return `None` if no pair qualifies.
  - `second_judge_false_pass(cases, second_records) -> dict` per task and fault type
  - CLI writes `runs/p14-calibration-v1/calibration.json` (the full table plus second-judge rates). If a pair is chosen, it also writes `configs/phase1/semantic-protocol.json` with `high`, `low`, `protocol_hash`, `request_hash` per judge and task, `jev_model_resolved` (from the records), `second_model`, `calibration_seed`, `calibration_set_sha256`, and `frozen_utc`. It refuses to overwrite an existing protocol file unless `--new-version` is given, which writes `semantic-protocol-v2.json` instead.

- [ ] **Step 1: Write the failing tests**

```python
def test_choose_prefers_least_uncertain_within_false_pass_limit(self): ...
def test_returns_none_when_no_pair_meets_limit(self): ...
def test_tie_breaks_by_higher_high_then_lower_low(self): ...
def test_errored_records_excluded_and_counted(self): ...
def test_freeze_refuses_overwrite(self): ...
```

- [ ] **Step 2: Run the tests to verify they fail.**
- [ ] **Step 3: Implement `scripts/calibrate_thresholds.py`.**
- [ ] **Step 4: Run the tests to verify they pass.**
- [ ] **Step 5: Commit the code** (not the protocol file yet). Message: `P1.4a: Add threshold calibration and protocol freeze`.

`MAX_FALSE_PASS = 0.02` is this plan's reading of "keep the false-pass rate low" in spec §5.2. Executors surface it to the owner at the Task 10 gate.

---

### Task 8: Audit sample, review queue, and owner review CLI

**Files:**
- Create: `scripts/audit_sample.py`
- Create: `scripts/review_disagreements.py`
- Test: `tests/test_audit_review.py`

**Interfaces:**
- Consumes: Jev pilot records, frozen protocol, `analyze_phase1._per_candidate_metrics(task, validate_records(candidates, references, contexts)[1])` for lexical scores (XSum `rougeL`, WMT14 `sentence_chrf`), second-judge audit records
- Produces:
  - `select_audit(jev_records: list[dict], lexical: dict[str, float], high: float, low: float, seed: int, sizes=(50, 25, 25)) -> list[dict]`. Strata: `low_lexical_pass` (confident pass with a lexical score below its input's median), `other_pass`, `fail`. Each row has `item_id`, `stratum`, and `weight` = (stratum population ÷ sampled count). If a stratum is smaller than its size, take it all with weight 1.
  - `reweighted_disagreement(sample: list[dict], second_by_id: dict) -> dict`: overall and per-stratum rates of `jev_decision != second_decision`, among items where the second judge is confident. Weighted by `weight`, plus an unweighted count.
  - `build_review_queue(sample, jev_by_id, second_by_id, cap=30, seed=...) -> list[str]`: item_ids where both judges are confident and disagree, randomly capped at 30 per task
  - CLI `audit_sample.py --out runs/p14-audit-v1 --seed 20261203` writes `sample.jsonl`. After the audit judge run, `--queue` writes `queue.json`.
  - `review_disagreements.py --queue runs/p14-audit-v1/queue.json --out runs/p14-review-v1/verdicts.jsonl`: a terminal loop. It shows task, input, source, reference and candidate only, never judge outputs. It reads `c` (correct), `e` (has an error), `?` (can't tell), `n` (note), `q` (quit). It appends `{item_id, verdict, note, reviewed_utc}` per answer and skips already-reviewed items on restart.

- [ ] **Step 1: Write the failing tests**

```python
def test_strata_sizes_and_weights(self): ...
def test_small_stratum_taken_whole_with_weight_one(self): ...
def test_sampling_is_seeded(self): ...
def test_reweighting_matches_hand_computed_example(self):
    # 2 strata: populations 100 and 10, samples 2 and 2, one disagreement in each
    self.assertAlmostEqual(result["weighted_rate"], (50*1 + 5*1) / (50*2 + 5*2))
def test_queue_only_confident_disagreements_capped(self): ...
def test_review_cli_never_prints_judge_fields(self):
    out = run_review_with_input(["c", "q"])
    for leak in ("p_task_valid", "pass", "fail", "second"):
        self.assertNotIn(leak, out)
def test_review_resume_skips_done(self): ...
```

- [ ] **Step 2: Run the tests to verify they fail.**
- [ ] **Step 3: Implement both scripts.**
- [ ] **Step 4: Run the tests to verify they pass.**
- [ ] **Step 5: Commit.** Message: `P1.4a: Add audit sampling and blind owner review`.

---

### Task 9: Semantic analysis

**Files:**
- Create: `scripts/analyze_semantic.py`
- Test: `tests/test_analyze_semantic.py`

**Interfaces:**
- Consumes: frozen protocol, Jev pilot records, second-judge uncertain and audit records, review verdicts, `analyze_phase1.bootstrap_mean_interval` and `_per_candidate_metrics`, calibration outputs
- Produces:
  - `pass_within_k(decisions_by_input: dict[int, list[str]], k: int) -> dict[int, float]`: 1.0 if any of the first k is `"pass"`, else 0.0. Ranks follow `candidate_rank`. Raise if an input has fewer than k decisions.
  - `curves(task, ...) -> dict`: for K in (1, 4, 16, 64), the mean and bootstrap 95% interval for `lexical_oracle`, `jev_scored`, `judge_resolved` and `reference_equivalent`, plus `share_pools_with_uncertain`
  - `threshold_sensitivity(...)`: `jev_scored` at each neighboring grid pair
  - CLI writes `runs/p14-semantic-analysis-v1/semantic-analysis.json` with the curves, calibration false-pass tables, reweighted disagreement, review outcomes, and spend (requests, tokens, USD per judge and stage).
  - `lexical_oracle` uses the same per-candidate metric as Task 8, best-of-k, matching `phase1-analysis.json` on the same inputs.

- [ ] **Step 1: Write the failing tests**

```python
def test_pass_within_k_is_monotone_and_prefix_based(self): ...
def test_uncertain_never_counts_as_pass(self): ...
def test_judge_resolved_uses_second_only_where_jev_uncertain(self):
    # Jev confident fail + second pass -> stays fail
    ...
def test_errored_items_count_as_not_pass_and_are_reported(self): ...
def test_lexical_oracle_matches_phase1_analysis_on_fixture(self): ...
```

- [ ] **Step 2: Run the tests to verify they fail.**
- [ ] **Step 3: Implement `scripts/analyze_semantic.py`.**
- [ ] **Step 4: Run the tests to verify they pass, then the full suite.** `.local/venv/Scripts/python.exe -m unittest discover -s tests -v` must pass completely.
- [ ] **Step 5: Commit.** Message: `P1.4a: Add semantic pass-within-K analysis`.

---

### Task 10: Stage 1 — calibration run (owner gate)

No new code. Each step is an operation with a check.

- [ ] **Step 1:** Run both dry runs: `judge_jev.py --items calibration --task both --dry-run` and `judge_second.py --group calibration --dry-run`. Report the counts and estimated or worst-case cost to the owner, and **stop for approved caps**.
- [ ] **Step 2:** Run both with the approved `--cap-usd`. Expected: one record per case and zero unresolved errors. Rerun to retry any errors.
- [ ] **Step 3:** Run `calibrate_thresholds.py`. If `choose_thresholds` returns `None`, **stop**. Report the table to the owner. Fixing it needs a wording change (new request hash) or a decision to accept a higher false-pass limit. Do not lower the bar silently.
- [ ] **Step 4:** Show the owner the chosen thresholds, the false-pass rates per fault type for both judges, and `MAX_FALSE_PASS`. On approval, commit `configs/phase1/semantic-protocol.json`. Message: `P1.4a: Freeze semantic judge protocol`.

### Task 11: Stages 2–3 — pilot, audit, review, report (owner gates)

- [ ] **Step 1:** Jev pilot dry run, then **stop for an approved cap**. Run it, rerunning until no errors remain.
- [ ] **Step 2:** Run `audit_sample.py`. Run the second-judge dry runs for `uncertain` and `audit`, then **stop for an approved cap**. Run both.
- [ ] **Step 3:** Run `audit_sample.py --queue`. Tell the owner how many items are queued per task, and how to start `review_disagreements.py`. Wait for the owner to finish.
- [ ] **Step 4:** Run `analyze_semantic.py`. Check that `lexical_oracle` for inputs 0–24 matches a recomputation from `phase1-analysis.json` per-input data.
- [ ] **Step 5:** Write the semantic appendix to `docs/results/phase1-report.md`, covering spec §5.6 items 1–7. Use the labels "Jev-scored", "judge-resolved" and "owner-reviewed", never "verified". State the XSum task-validity limitation from spec §5.2. Also state that TypeSafe's documentation (checked 2026-12-02) says nothing about non-English input, so WMT14 results rest only on this project's calibration and audit. Update the P1.4a status in `docs/implementation-phases-0-1.md` and the status line in `docs/semantic-evaluation.md`. Commit. Message: `P1.4a: Report pilot semantic evaluation`.
- [ ] **Step 6:** Ask the owner whether to request a cap for scoring all 200 inputs (stage 4). Do not run it without one.
