import json
import sys
import tempfile
import warnings
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from judge_cache import JudgeCache, SpendCapReached, SpendMeter, second_cost, spent_from_cache
import judge_second
from judge_second import (
    BatchMismatch, EstimateExceeded, IntentWithoutBatch, UnknownResult, build_batch_requests, custom_id_for, parse_result,
    run_second_judge, select_uncertain, worst_case_cost,
)
from semantic_protocol import SECOND_EFFORT, SECOND_JUDGE_SCHEMA, SECOND_MAX_TOKENS, SECOND_MODEL, request_hash

GOOD = {q: {"answer": a, "reason": "r"} for q, a in
        (("equivalent", "yes"), ("task_valid", "yes"), ("material_error", "no"))}


def item(n, task="xsum", **extra):
    base = {"item_id": f"c{n}", "task": task, "input_id": n, "candidate_rank": n,
            "instructions": "summarize", "source": f"source {n}", "reference": f"ref {n}",
            "candidate": f"cand {n}", "skip_reason": None}
    base.update(extra)
    return base


def message(text=None, stop="end_turn", inp=1000, out=200, model="claude-opus-5-5-resolved", blocks=None):
    content = blocks if blocks is not None else [
        SimpleNamespace(type="thinking", thinking="hmm"),
        SimpleNamespace(type="text", text=json.dumps(GOOD) if text is None else text)]
    return SimpleNamespace(content=content, stop_reason=stop, model=model,
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out))


def succeeded(cid, **kw):
    return SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=message(**kw)))


def other(cid, kind):
    return SimpleNamespace(custom_id=cid, result=SimpleNamespace(type=kind))


class FakeBatches:
    def __init__(self, outcome, polls_before_end=1):
        self.outcome = outcome  # callable(custom_id, item_index) -> result
        self.polls_before_end = polls_before_end
        self.created = []
        self.retrieved = 0
        self.result_calls = 0

    def create(self, *, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"batch_{len(self.created)}")

    def retrieve(self, batch_id):
        self.retrieved += 1
        done = self.retrieved > self.polls_before_end
        return SimpleNamespace(id=batch_id, processing_status="ended" if done else "in_progress")

    def results(self, batch_id):
        self.result_calls += 1
        reqs = self.created[int(batch_id.split("_")[1]) - 1]
        return [self.outcome(r["custom_id"], k) for k, r in enumerate(reqs)]


class FakeClient:
    def __init__(self, outcome=None, **kw):
        self.messages = SimpleNamespace(batches=FakeBatches(outcome or (lambda cid, k: succeeded(cid)), **kw))


def setup(tmp, cap=100.0):
    cache = JudgeCache(Path(tmp) / "cache.jsonl")
    return cache, SpendMeter(cap_usd=cap, spent_usd=spent_from_cache(cache))


class ParseTests(unittest.TestCase):
    def test_success_record(self):
        rec = parse_result(succeeded("x"), item(1))
        self.assertEqual(rec["judge"], "second")
        self.assertEqual(rec["decision"], "pass")
        self.assertEqual(rec["judge_model_resolved"], "claude-opus-5-5-resolved")
        self.assertEqual(rec["request_hash"], request_hash("second", "xsum"))
        self.assertIsNone(rec["error"])
        self.assertAlmostEqual(rec["cost_usd"], second_cost(1000, 200))

    def test_refusal_and_expired_become_errors_not_fails(self):
        refusal = parse_result(succeeded("x", stop="refusal", text=""), item(1))
        self.assertIsNotNone(refusal["error"])
        self.assertIsNone(refusal["decision"])
        self.assertGreater(refusal["cost_usd"], 0)  # billed
        maxed = parse_result(succeeded("x", stop="max_tokens", text="{"), item(1))
        self.assertIsNotNone(maxed["error"])
        self.assertGreater(maxed["cost_usd"], 0)
        for kind in ("expired", "canceled", "errored"):
            rec = parse_result(other("x", kind), item(1))
            self.assertIsNotNone(rec["error"], kind)
            self.assertIsNone(rec["decision"])
            self.assertEqual(rec["cost_usd"], 0)

    def test_invalid_json_is_error(self):
        for text in ("not json", json.dumps({"equivalent": GOOD["equivalent"]}),
                     json.dumps({**GOOD, "task_valid": {"answer": "maybe", "reason": "r"}}),
                     json.dumps([1])):
            rec = parse_result(succeeded("x", text=text), item(1))
            self.assertIsNotNone(rec["error"], text)
            self.assertIsNone(rec["decision"])
            self.assertGreater(rec["cost_usd"], 0)

    def test_no_text_block_is_error(self):
        rec = parse_result(succeeded("x", blocks=[SimpleNamespace(type="thinking", thinking="t")]), item(1))
        self.assertIsNotNone(rec["error"])


class RunTests(unittest.TestCase):
    def test_custom_id_mapping_round_trips(self):
        items = [item(n) for n in range(5)]
        reqs = build_batch_requests(items)
        self.assertEqual([r["custom_id"] for r in reqs], [custom_id_for(i["item_id"]) for i in items])
        for r in reqs:
            self.assertEqual(len(r["custom_id"]), 60)
            p = r["params"]
            self.assertEqual(p["model"], SECOND_MODEL)
            self.assertEqual(p["max_tokens"], SECOND_MAX_TOKENS)
            self.assertNotIn("thinking", p)
            self.assertNotIn("temperature", p)
            self.assertNotIn("fallbacks", p)
        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient()
            records = run_second_judge(items, client, cache, meter, 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual([r["item_id"] for r in records], [i["item_id"] for i in items])
            log = [json.loads(l) for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual([r["event"] for r in log], ["intent", "submitted", "finished"])
            entry = log[1]["custom_ids"][custom_id_for("c3")]
            self.assertEqual(entry["item_id"], "c3")
            self.assertEqual(entry["request_hash"], request_hash("second", "xsum"))
            self.assertNotIn("source 3", json.dumps(log))  # no held-out text in the log
            self.assertEqual(log[-1], {"event": "finished", "batch_id": "batch_1"})

    def test_worst_case_over_cap_submits_nothing(self):
        items = [item(n) for n in range(3)]
        estimate = worst_case_cost(items)
        self.assertGreater(estimate, 3 * SECOND_MAX_TOKENS * 10 / 1e6 - 1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp, cap=estimate * 0.99)
            client = FakeClient()
            with self.assertRaises(SpendCapReached):
                run_second_judge(items, client, cache, meter, 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(client.messages.batches.created, [])
            self.assertFalse((Path(tmp) / "batches.jsonl").exists())

    def test_restart_resumes_existing_batch_instead_of_resubmitting(self):
        items = [item(n) for n in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient()

            class Crash(Exception):
                pass

            def boom(s):
                raise Crash

            with self.assertRaises(Crash):
                run_second_judge(items, client, cache, meter, 0, out_dir=tmp, sleep=boom)
            self.assertEqual(len(client.messages.batches.created), 1)
            cache2, meter2 = setup(tmp)
            records = run_second_judge(items, client, cache2, meter2, 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(len(client.messages.batches.created), 1)  # no resubmission
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r["error"] is None for r in records))
            # finished: a third run submits nothing and polls nothing
            polls = client.messages.batches.retrieved
            run_second_judge(items, client, *setup(tmp), 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(len(client.messages.batches.created), 1)
            self.assertEqual(client.messages.batches.retrieved, polls)

    def test_resume_refuses_when_items_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient()

            def boom(s):
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                run_second_judge([item(1), item(2)], client, cache, meter, 0, out_dir=tmp, sleep=boom)
            with self.assertRaises(BatchMismatch):
                run_second_judge([item(1), item(9)], client, *setup(tmp), 0, out_dir=tmp,
                                 sleep=lambda s: None)
            self.assertEqual(len(client.messages.batches.created), 1)

    def test_only_failed_items_resubmitted_on_rerun(self):
        items = [item(n) for n in range(4)]
        bad = {custom_id_for("c1"): "expired", custom_id_for("c2"): "refusal"}

        def outcome(cid, k):
            if bad.get(cid) == "expired":
                return other(cid, "expired")
            if bad.get(cid) == "refusal":
                return succeeded(cid, stop="refusal", text="")
            return succeeded(cid)

        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient(outcome)
            first = run_second_judge(items, client, cache, meter, 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(sum(1 for r in first if r["error"]), 2)
            spent_after_first = meter.spent_usd
            cache2, meter2 = setup(tmp)
            self.assertAlmostEqual(meter2.spent_usd, spent_after_first)
            client.messages.batches.outcome = lambda cid, k: succeeded(cid)
            second = run_second_judge(items, client, cache2, meter2, 0, out_dir=tmp, sleep=lambda s: None)
            sent = [r["custom_id"] for r in client.messages.batches.created[1]]
            self.assertEqual(sorted(sent), sorted([custom_id_for("c1"), custom_id_for("c2")]))
            self.assertTrue(all(r["error"] is None for r in second))

    def test_polling_uses_injected_sleep(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient(polls_before_end=3)
            naps = []
            run_second_judge([item(1)], client, cache, meter, 7, out_dir=tmp, sleep=naps.append)
            self.assertEqual(naps, [7, 7, 7])

    def test_unknown_custom_id_raises_after_caching_known(self):
        def outcome(cid, k):
            return succeeded("bogus") if k == 1 else succeeded(cid)

        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            with self.assertRaises(UnknownResult) as ctx:
                run_second_judge([item(1), item(2)], FakeClient(outcome), cache, meter, 0,
                                 out_dir=tmp, sleep=lambda s: None)
            self.assertEqual([r["item_id"] for r in ctx.exception.records], ["c1", "c2"])
            self.assertIsNotNone(cache.get("c1", "second", request_hash("second", "xsum")))
            events = [json.loads(l)["event"] for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["intent", "submitted"])  # not marked finished

    def test_estimate_exceeded_writes_everything_then_raises(self):
        def outcome(cid, k):
            return succeeded(cid, inp=10_000_000, out=0)  # far above the estimate

        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            with self.assertRaises(EstimateExceeded) as ctx:
                run_second_judge([item(1), item(2)], FakeClient(outcome), cache, meter, 0,
                                 out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(len(ctx.exception.records), 2)
            self.assertAlmostEqual(meter.spent_usd, 2 * second_cost(10_000_000, 0))
            self.assertAlmostEqual(spent_from_cache(JudgeCache(Path(tmp) / "cache.jsonl")), meter.spent_usd)
            events = [json.loads(l)["event"] for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["intent", "submitted", "finished"])

    def test_missing_result_is_error_and_item_is_retried(self):
        class Short(FakeBatches):
            def results(self, batch_id):
                return super().results(batch_id)[:1]

        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient()
            client.messages.batches.__class__ = Short
            recs = run_second_judge([item(1), item(2)], client, cache, meter, 0, out_dir=tmp,
                                    sleep=lambda s: None)
            self.assertIsNone(recs[0]["error"])
            self.assertIsNotNone(recs[1]["error"])
            self.assertIsNone(recs[1]["decision"])


class CrashAfterResults(Exception):
    pass


def crash_run(items, client, tmp, **kw):
    """Run until polling starts, then crash (batch submitted, nothing cached)."""
    def boom(s):
        raise CrashAfterResults
    cache, meter = setup(tmp)
    with kw.get("ctx", unittest.TestCase()).assertRaises(CrashAfterResults):
        run_second_judge(items, client, cache, meter, 0, out_dir=tmp, sleep=boom)


class FixRound1Tests(unittest.TestCase):
    def test_exact_params_sent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            client = FakeClient()
            run_second_judge([item(1)], client, cache, meter, 0, out_dir=tmp, sleep=lambda s: None)
            params = client.messages.batches.created[0][0]["params"]
            self.assertEqual(params["output_config"], {
                "effort": "medium", "format": {"type": "json_schema", "schema": SECOND_JUDGE_SCHEMA}})
            self.assertEqual(params["max_tokens"], SECOND_MAX_TOKENS)
            self.assertEqual(params["model"], SECOND_MODEL)
            self.assertEqual(SECOND_EFFORT, "medium")
            for absent in ("thinking", "temperature", "fallbacks", "system"):
                self.assertNotIn(absent, params)

    def test_usage_unknown_billed_at_worst_case(self):
        it = item(1)
        res = succeeded("x")
        res.result.message.usage = SimpleNamespace(input_tokens=None, output_tokens=None)
        rec = parse_result(res, it)
        self.assertTrue(rec["usage_unknown"])
        self.assertAlmostEqual(rec["cost_usd"], worst_case_cost([it]))
        self.assertIsNone(rec["error"])

    def test_superset_resume_caches_and_meters_extras(self):
        items = [item(n) for n in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            crash_run(items, client, tmp, ctx=self)
            cache, meter = setup(tmp)
            records = run_second_judge(items[:1], client, cache, meter, 0, out_dir=tmp,
                                       sleep=lambda s: None)
            self.assertEqual([r["item_id"] for r in records], ["c0"])
            self.assertEqual(len(client.messages.batches.created), 1)
            for n in range(3):
                self.assertIsNotNone(cache.get(f"c{n}", "second", request_hash("second", "xsum")))
            self.assertAlmostEqual(meter.spent_usd, 3 * second_cost(1000, 200))
            events = [json.loads(l)["event"] for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1], "finished")

    def test_resume_does_not_double_meter_billed_error(self):
        items = [item(1), item(2)]

        def outcome(cid, k):
            return succeeded(cid, stop="refusal", text="") if k == 0 else succeeded(cid)

        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(outcome)
            crash_run(items, client, tmp, ctx=self)
            cache, meter = setup(tmp)
            # Simulate a crash mid-caching: the billed refusal for c1 is already cached for batch_1.
            first = parse_result(outcome(custom_id_for("c1"), 0), {"item_id": "c1", "task": "xsum"}, "batch_1")
            cache.put(first)
            meter.add(first["cost_usd"])
            cache2, meter2 = setup(tmp)
            self.assertAlmostEqual(meter2.spent_usd, second_cost(1000, 200))
            records = run_second_judge(items, client, cache2, meter2, 0, out_dir=tmp, sleep=lambda s: None)
            self.assertAlmostEqual(meter2.spent_usd, 2 * second_cost(1000, 200))  # c1 once, c2 once
            rows = [json.loads(l) for l in (Path(tmp) / "cache.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(r["item_id"] for r in rows), ["c1", "c2"])  # no duplicate row
            self.assertIsNotNone(records[0]["error"])
            self.assertEqual(len(records), 2)

    def test_crash_after_results_cached_before_finished_row(self):
        items = [item(n) for n in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            cache, meter = setup(tmp)
            real_append = judge_second._append

            def failing(path, row):
                if row["event"] == "finished":
                    raise CrashAfterResults
                real_append(path, row)

            judge_second._append = failing
            try:
                with self.assertRaises(CrashAfterResults):
                    run_second_judge(items, client, cache, meter, 0, out_dir=tmp, sleep=lambda s: None)
            finally:
                judge_second._append = real_append
            spent = meter.spent_usd
            cache2, meter2 = setup(tmp)
            self.assertAlmostEqual(meter2.spent_usd, spent)
            records = run_second_judge(items, client, cache2, meter2, 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(len(client.messages.batches.created), 1)
            self.assertAlmostEqual(meter2.spent_usd, spent)  # nothing metered twice
            self.assertEqual(len((Path(tmp) / "cache.jsonl").read_text().splitlines()), 2)
            self.assertEqual(len(records), 2)
            events = [json.loads(l)["event"] for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1], "finished")

    def test_request_hash_mismatch_on_resume_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            crash_run([item(1)], client, tmp, ctx=self)
            log = Path(tmp) / "batches.jsonl"
            rows = [json.loads(l) for l in log.read_text().splitlines()]
            for row in rows:
                for entry in row.get("custom_ids", {}).values():
                    entry["request_hash"] = "0" * 64
            log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(BatchMismatch):
                run_second_judge([item(1)], client, *setup(tmp), 0, out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(len(client.messages.batches.created), 1)

    def test_intent_without_batch_id_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            class FailCreate(FakeBatches):
                def create(self, *, requests):
                    raise TimeoutError("lost")

            client = FakeClient()
            client.messages.batches.__class__ = FailCreate
            with self.assertRaises(TimeoutError):
                run_second_judge([item(1)], client, *setup(tmp), 0, out_dir=tmp, sleep=lambda s: None)
            events = [json.loads(l)["event"] for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["intent"])
            ok = FakeClient()
            with self.assertRaises(IntentWithoutBatch) as ctx:
                run_second_judge([item(1)], ok, *setup(tmp), 0, out_dir=tmp, sleep=lambda s: None)
            self.assertIn("Anthropic console", str(ctx.exception))
            self.assertEqual(ok.messages.batches.created, [])

    def test_truncated_final_line_in_batches_log_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            crash_run([item(1)], client, tmp, ctx=self)
            log = Path(tmp) / "batches.jsonl"
            with open(log, "a", encoding="utf-8") as f:
                f.write('{"event": "finis')  # crash fragment, no newline
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                recs = run_second_judge([item(1)], client, *setup(tmp), 0, out_dir=tmp,
                                        sleep=lambda s: None)
            self.assertTrue(any("partial last line" in str(w.message) for w in caught))
            self.assertEqual(len(client.messages.batches.created), 1)
            self.assertIsNone(recs[0]["error"])
            rows = [json.loads(l) for l in log.read_text().splitlines()]  # all lines valid again
            self.assertEqual(rows[-1]["event"], "finished")

    def test_malformed_middle_line_in_batches_log_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            crash_run([item(1)], client, tmp, ctx=self)
            log = Path(tmp) / "batches.jsonl"
            log.write_text("garbage\n" + log.read_text())
            with self.assertRaises(ValueError):
                run_second_judge([item(1)], client, *setup(tmp), 0, out_dir=tmp, sleep=lambda s: None)

    def test_unknown_custom_id_runs_estimate_check_first(self):
        def outcome(cid, k):
            return succeeded("bogus") if k == 1 else succeeded(cid, inp=10_000_000, out=0)

        with tempfile.TemporaryDirectory() as tmp:
            cache, meter = setup(tmp)
            with self.assertRaises(EstimateExceeded) as ctx:
                run_second_judge([item(1), item(2)], FakeClient(outcome), cache, meter, 0,
                                 out_dir=tmp, sleep=lambda s: None)
            self.assertEqual(len(ctx.exception.records), 2)
            self.assertGreater(meter.spent_usd, 0)


class SelectTests(unittest.TestCase):
    def test_select_uncertain_includes_jev_errors(self):
        lookup = {f"c{n}": item(n) for n in range(5)}
        recs = [
            {"item_id": "c0", "p_task_valid": 0.9, "p_material_error": 0.1, "error": None},   # pass
            {"item_id": "c1", "p_task_valid": 0.1, "p_material_error": 0.5, "error": None},   # fail
            {"item_id": "c2", "p_task_valid": 0.5, "p_material_error": 0.5, "error": None},   # uncertain
            {"item_id": "c3", "p_task_valid": None, "p_material_error": None, "error": "boom"},
            {"item_id": "c4", "p_task_valid": None, "p_material_error": None, "error": None,
             "skip_reason": "identical"},
        ]
        picked = select_uncertain(recs, 0.7, 0.3, lookup)
        self.assertEqual([i["item_id"] for i in picked], ["c2", "c3"])

    def test_missing_inputs_fail_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(judge_second.ROOT) / "runs" / "p14-test-second-tmp"
            orig = (judge_second.PROTOCOL_PATH, judge_second.AUDIT_SAMPLE)
            judge_second.PROTOCOL_PATH = Path(tmp) / "none.json"
            judge_second.AUDIT_SAMPLE = Path(tmp) / "none.jsonl"
            try:
                for group in ("uncertain", "audit"):
                    rc = judge_second.main(["--group", group, "--out", str(out), "--cap-usd", "1",
                                            "--dry-run", "--jev-records", str(Path(tmp) / "r.jsonl")])
                    self.assertEqual(rc, 2)
            finally:
                judge_second.PROTOCOL_PATH, judge_second.AUDIT_SAMPLE = orig
            self.assertFalse(out.exists())


def calib_item(task, n, kind, fault):
    return item(n, task=task, item_id=f"{task}:calib:{n}:{kind}:{fault}", kind=kind, fault_type=fault)


CALIB = [calib_item(t, n, k, f) for t in ("xsum", "wmt14") for n in range(3)
         for k, f in (("known_wrong", "negation_flip"), ("known_wrong", "entity_swap"),
                      ("known_right", "identity"))]


class Patched:
    """Point judge_second's module globals at a temp root and fakes; restore on exit."""

    def __init__(self, root, client=None, items=CALIB):
        import judge_jev
        self.targets = [(judge_jev, "ROOT", Path(root)),
                        (judge_second, "load_items", lambda stage, tasks, **kw: [dict(i) for i in items]),
                        (judge_second, "make_client", lambda: client)]

    def __enter__(self):
        self.saved = [(m, n, getattr(m, n)) for m, n, _ in self.targets]
        for m, n, v in self.targets:
            setattr(m, n, v)
        return self

    def __exit__(self, *exc):
        for m, n, v in self.saved:
            setattr(m, n, v)


def run_main(argv):
    import contextlib
    import io
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = judge_second.main(argv)
    return code, out.getvalue(), err.getvalue()


class ProbeTests(unittest.TestCase):
    def test_limit_dry_run_lists_items_and_sends_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient()
            with Patched(tmp, client):
                code, out, err = run_main(["--group", "calibration", "--out", "runs/p14-second-probe-t",
                                           "--cap-usd", "1", "--limit", "4", "--dry-run"])
            self.assertEqual(code, 0, err)
            self.assertIn("items=4", out)
            lines = [l for l in out.splitlines() if l.strip().startswith("item ")]
            self.assertEqual(len(lines), 4)
            self.assertEqual(sum("task=wmt14" in l for l in lines), 2)
            self.assertTrue(all("output_tokens=- stop_reason=- (not sent)" in l for l in lines))
            self.assertIn(f"SECOND_MAX_TOKENS={SECOND_MAX_TOKENS}", out)
            self.assertEqual(client.messages.batches.created, [])
            self.assertFalse((Path(tmp) / "runs").exists())

    def test_probe_result_prints_output_tokens_and_stop_reason(self):
        def outcome(cid, k):
            return succeeded(cid, stop="max_tokens", text="{", out=SECOND_MAX_TOKENS) if k == 0 else succeeded(cid, out=321)

        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(outcome, polls_before_end=0)
            with Patched(tmp, client):
                code, out, err = run_main(["--group", "calibration", "--out", "runs/p14-second-probe-t",
                                           "--cap-usd", "1", "--limit", "3", "--poll-seconds", "0"])
            self.assertEqual(code, 0, err)
            self.assertEqual(len(client.messages.batches.created[0]), 3)
            result = out[out.index("wrote "):]  # the listing after the run
            lines = [l for l in result.splitlines() if l.strip().startswith("item ")]
            self.assertEqual(len(lines), 3)
            self.assertEqual(sum(f"output_tokens={SECOND_MAX_TOKENS} stop_reason=max_tokens" in l for l in lines), 1)
            self.assertEqual(sum("output_tokens=321 stop_reason=end_turn" in l for l in lines), 2)
            self.assertIn(f"max_output_tokens={SECOND_MAX_TOKENS}", out)
            self.assertNotIn("source 0", out)  # ids and sizes only, no text

    def test_limit_run_never_shrinks_the_stage_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(polls_before_end=0)
            argv = ["--group", "calibration", "--out", "runs/p14-second-cal-t", "--cap-usd", "1",
                    "--poll-seconds", "0"]
            path = Path(tmp) / "runs" / "p14-second-cal-t" / "records.jsonl"

            def ids():
                return [json.loads(l)["item_id"] for l in path.read_text(encoding="utf-8").splitlines()]

            with Patched(tmp, client):
                self.assertEqual(run_main(argv + ["--limit", "2"])[0], 0)
                self.assertEqual(len(ids()), 2)
                self.assertEqual(run_main(argv)[0], 0)
                self.assertEqual(ids(), [i["item_id"] for i in CALIB])
                self.assertEqual(run_main(argv + ["--limit", "1"])[0], 0)
                self.assertEqual(ids(), [i["item_id"] for i in CALIB])
            self.assertEqual(sum(len(b) for b in client.messages.batches.created), len(CALIB))

    def test_protocol_flag_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Patched(tmp, FakeClient()):
                code, _, err = run_main(["--group", "uncertain", "--out", "runs/p14-x", "--cap-usd", "1",
                                         "--dry-run", "--protocol", str(Path(tmp) / "nope.json")])
            self.assertEqual(code, 2)
            self.assertIn("nope.json", err)


def frozen_protocol(high=0.7, low=0.3):
    from semantic_protocol import JUDGES, TASKS, protocol_hash
    return {"high": high, "low": low, "protocol_hash": protocol_hash(high, low),
            "request_hash": {j: {t: request_hash(j, t) for t in TASKS} for j in JUDGES}}


PILOT = [item(n, task=t, item_id=f"{t}:test:0:candidate:{n}") for t in ("xsum", "wmt14") for n in range(2)]


class SecondFreezeGuardTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.proto = self.tmp / "proto.json"
        self.sample = self.tmp / "sample.jsonl"
        self.sample.write_text("".join(json.dumps({"item_id": i["item_id"], "task": i["task"],
                                                   "stratum": "fail", "weight": 1}) + "\n"
                                       for i in PILOT), encoding="utf-8")
        self.jev = self.tmp / "jev.jsonl"
        self.jev.write_text("".join(json.dumps({"item_id": i["item_id"], "p_task_valid": 0.5,
                                                "p_material_error": 0.5, "error": None}) + "\n"
                                    for i in PILOT), encoding="utf-8")
        self.saved = judge_second.AUDIT_SAMPLE
        judge_second.AUDIT_SAMPLE = self.sample
        self.addCleanup(setattr, judge_second, "AUDIT_SAMPLE", self.saved)

    def run_group(self, group, *extra):
        with Patched(self.tmp, None, items=PILOT):
            return run_main(["--group", group, "--out", "runs/p14-second-t", "--cap-usd", "1",
                             "--protocol", str(self.proto), "--jev-records", str(self.jev),
                             "--poll-seconds", "0", *extra])

    def test_held_out_groups_refused_without_valid_freeze(self):
        stale = frozen_protocol()
        stale["request_hash"]["second"]["wmt14"] = "0" * 64
        for proto, needle in ((None, "not found"), (dict(frozen_protocol(), protocol_hash="x"), "protocol_hash"),
                              (stale, "request_hash[second]")):
            if proto is None:
                self.proto.unlink(missing_ok=True)
            else:
                self.proto.write_text(json.dumps(proto), encoding="utf-8")
            for group in ("uncertain", "audit"):
                code, out, err = self.run_group(group)
                self.assertEqual(code, 2, (group, needle))
                self.assertIn("refusing to judge held-out items", err)
                self.assertIn(needle, err)
                self.assertFalse((self.tmp / "runs").exists())

    def test_dry_run_warns_but_runs(self):
        stale = frozen_protocol()
        stale["request_hash"]["second"]["xsum"] = "0" * 64
        self.proto.write_text(json.dumps(stale), encoding="utf-8")
        for group in ("uncertain", "audit"):
            code, out, err = self.run_group(group, "--dry-run")
            self.assertEqual(code, 0, err)
            self.assertIn("WARNING: the freeze guard would refuse a real run", err)
            self.assertIn("items=4", out)

    def test_valid_freeze_passes_without_warning(self):
        self.proto.write_text(json.dumps(frozen_protocol()), encoding="utf-8")
        code, out, err = self.run_group("audit", "--dry-run")
        self.assertEqual(code, 0, err)
        self.assertNotIn("WARNING", err)

    def test_calibration_group_is_not_gated(self):
        with Patched(self.tmp, None):
            code, out, err = run_main(["--group", "calibration", "--out", "runs/p14-second-t",
                                       "--cap-usd", "1", "--dry-run",
                                       "--protocol", str(self.tmp / "missing.json")])
        self.assertEqual(code, 0, err)
        self.assertNotIn("freeze guard", err)


if __name__ == "__main__":
    unittest.main()
