import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from judge_cache import JudgeCache, SpendCapReached, SpendMeter, second_cost, spent_from_cache
import judge_second
from judge_second import (
    BatchMismatch, EstimateExceeded, build_batch_requests, custom_id_for, parse_result,
    run_second_judge, select_uncertain, worst_case_cost,
)
from semantic_protocol import SECOND_MAX_TOKENS, SECOND_MODEL, request_hash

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
            self.assertEqual(log[0]["event"], "submitted")
            self.assertEqual(log[0]["custom_ids"][custom_id_for("c3")], "c3")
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
            with self.assertRaises(RuntimeError):
                run_second_judge([item(1), item(2)], FakeClient(outcome), cache, meter, 0,
                                 out_dir=tmp, sleep=lambda s: None)
            self.assertIsNotNone(cache.get("c1", "second", request_hash("second", "xsum")))
            events = [json.loads(l)["event"] for l in (Path(tmp) / "batches.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["submitted"])  # not marked finished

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
            self.assertEqual(events, ["submitted", "finished"])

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


if __name__ == "__main__":
    unittest.main()
