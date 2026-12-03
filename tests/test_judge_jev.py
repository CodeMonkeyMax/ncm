import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from typesafe_sdk import (
    TypeSafeAPIConnectionError, TypeSafeAPIError, TypeSafeAPIResponseValidationError,
    TypeSafeAuthenticationError, TypeSafeError,
)

from judge_cache import JudgeCache, SpendCapReached, SpendMeter, spent_from_cache
import judge_jev
from judge_jev import EstimateExceeded, estimate_cost, score_with_jev, select_items
from semantic_protocol import JEV_MODEL, request_hash


def item(n, task="xsum", **extra):
    base = {"item_id": f"c{n}", "task": task, "input_id": n, "candidate_rank": n,
            "instructions": "summarize", "source": f"source {n}", "reference": f"ref {n}",
            "candidate": f"cand {n}", "skip_reason": None, "dedupe_key": f"k{n}"}
    base.update(extra)
    return base


class FakeClient:
    def __init__(self, tokens=100, fail=None, model="jev-1.14.0-resolved", models=None, noul=None):
        self.calls = 0
        self.kwargs = []
        self.tokens = tokens
        self.fail = fail  # callable(call_number) -> exception or None
        self.model = model
        self.models = models  # per-call model names
        self.noul = noul  # override answer value

    def system_one(self, *, state, questions, model=None):
        self.calls += 1
        self.kwargs.append({"state": state, "questions": questions, "model": model})
        if self.fail:
            exc = self.fail(self.calls)
            if exc:
                raise exc
        values = {"equivalent": 0.9, "task_valid": 0.8, "material_error": 0.1}
        answers = {q: SimpleNamespace(noul=values[q] if self.noul is None else self.noul[0])
                   for q in questions}
        model = self.models[self.calls - 1] if self.models else self.model
        return SimpleNamespace(model=model, answers=answers,
                               usage=SimpleNamespace(input_tokens=self.tokens),
                               request_id=f"req{self.calls}")


class ScorerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.cache = JudgeCache(self.dir / "cache.jsonl")
        self.meter = SpendMeter(cap_usd=10.0)

    def run_score(self, items, client, **kw):
        return score_with_jev(items, client, self.cache, self.meter, **kw)

    def test_records_probabilities_and_resolved_model(self):
        fake = FakeClient()
        [rec] = self.run_score([item(1)], fake)
        self.assertEqual(fake.kwargs[0]["model"], JEV_MODEL)
        self.assertEqual(rec["judge_model_resolved"], "jev-1.14.0-resolved")
        self.assertEqual((rec["p_equivalent"], rec["p_task_valid"], rec["p_material_error"]), (0.9, 0.8, 0.1))
        self.assertEqual(rec["judge"], "jev")
        self.assertEqual(rec["request_hash"], request_hash("jev", "xsum"))
        self.assertEqual(rec["input_tokens"], 100)
        self.assertAlmostEqual(rec["cost_usd"], 100 * 0.042 / 1e6)
        self.assertEqual(rec["request_id"], "req1")
        self.assertIsNone(rec["error"])
        self.assertIsNone(rec["reused_from"])
        self.assertNotIn("decision", rec)
        self.assertAlmostEqual(self.meter.spent_usd, rec["cost_usd"])
        self.assertEqual(set(fake.kwargs[0]["state"]),
                         {"task", "instructions", "source", "reference", "candidate"})

    def test_cached_item_is_not_resent(self):
        fake = FakeClient()
        items = [item(1), item(2)]
        first = self.run_score(items, fake)
        second = self.run_score(items, fake)
        self.assertEqual(fake.calls, len(items))
        self.assertEqual([r["p_task_valid"] for r in second], [r["p_task_valid"] for r in first])
        spent = self.meter.spent_usd
        self.run_score(items, fake)
        self.assertEqual(self.meter.spent_usd, spent)

    def test_api_error_recorded_then_retried_on_rerun(self):
        fake = FakeClient(fail=lambda n: TypeSafeAPIConnectionError("boom") if n == 1 else None)
        recs = self.run_score([item(1), item(2)], fake)
        self.assertEqual(fake.calls, 2)
        self.assertIn("boom", recs[0]["error"])
        self.assertIsNone(recs[0]["p_task_valid"])
        self.assertEqual(recs[0]["cost_usd"], 0.0)
        self.assertNotIn("decision", recs[0])
        self.assertIsNone(recs[1]["error"])
        self.assertEqual(len(self.cache.errors()), 1)
        recs = self.run_score([item(1), item(2)], fake)
        self.assertEqual(fake.calls, 3)  # only the failed item was retried
        self.assertIsNone(recs[0]["error"])
        self.assertEqual(self.cache.errors(), [])

    def test_generic_api_error_is_recorded(self):
        fake = FakeClient(fail=lambda n: TypeSafeAPIError(500, "bad", httpx2.Headers()))
        [rec] = self.run_score([item(1)], fake)
        self.assertIsNotNone(rec["error"])

    def test_authentication_error_aborts_without_recording(self):
        fake = FakeClient(fail=lambda n: TypeSafeAuthenticationError(401, "nope", httpx2.Headers()))
        with self.assertRaises(TypeSafeAuthenticationError):
            self.run_score([item(1), item(2)], fake)
        self.assertEqual(fake.calls, 1)

    def test_skip_reason_items_never_call(self):
        fake = FakeClient()
        [rec] = self.run_score([item(1, skip_reason="generation_error")], fake)
        self.assertEqual(fake.calls, 0)
        self.assertEqual(rec["skip_reason"], "generation_error")
        self.assertIsNone(rec["p_task_valid"])
        self.assertIsNone(rec["error"])
        self.assertEqual(rec["cost_usd"], 0.0)

    def test_duplicate_text_reuses_record(self):
        fake = FakeClient()
        a, b = item(1), item(2, dedupe_key="k1")
        r1, r2 = self.run_score([a, b], fake)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(r2["reused_from"], "c1")
        self.assertEqual(r2["item_id"], "c2")
        self.assertEqual(r2["cost_usd"], 0)
        self.assertEqual(r2["p_task_valid"], r1["p_task_valid"])
        self.assertAlmostEqual(self.meter.spent_usd, r1["cost_usd"])
        self.run_score([a, b], fake)
        self.assertEqual(fake.calls, 1)

    def test_reuse_across_runs_via_cache(self):
        fake = FakeClient()
        self.run_score([item(1)], fake)
        _, r2 = self.run_score([item(1), item(2, dedupe_key="k1")], fake)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(r2["reused_from"], "c1")

    def test_missing_dedupe_key_and_rank(self):
        fake = FakeClient()
        a, b = item(1), item(2)
        for x in (a, b):
            del x["dedupe_key"], x["candidate_rank"]
        recs = self.run_score([a, b], fake)
        self.assertEqual(fake.calls, 2)
        self.assertIsNone(recs[0]["candidate_rank"])
        self.assertIsNone(recs[1]["reused_from"])

    def test_cap_stops_before_overspend(self):
        fake = FakeClient()
        with self.assertRaises(SpendCapReached):
            score_with_jev(
                [item(1)], fake, self.cache, SpendMeter(cap_usd=0.0))
        self.assertEqual(fake.calls, 0)

    def test_cap_midway_keeps_earlier_records(self):
        fake = FakeClient()
        one = estimate_cost(item(1))
        actual = 100 * 0.042 / 1e6
        self.assertLess(actual, one)
        # Cap lets the first call start, and the first call does not use it up
        # (spent < cap after it), but the second call's worst case no longer fits.
        meter = SpendMeter(cap_usd=one + actual / 2)
        with self.assertRaises(SpendCapReached) as ctx:
            score_with_jev([item(1), item(2)], fake, self.cache, meter)
        self.assertEqual(fake.calls, 1)
        self.assertLess(meter.spent_usd, meter.cap_usd)
        self.assertEqual([r["item_id"] for r in ctx.exception.records], ["c1"])
        self.assertIsNotNone(self.cache.get("c1", "jev", request_hash("jev", "xsum")))

    def test_actual_cost_above_estimate_halts_run(self):
        fake = FakeClient(tokens=1_000_000)
        with self.assertRaises(EstimateExceeded) as ctx:
            self.run_score([item(1), item(2)], fake)
        self.assertEqual(fake.calls, 1)
        self.assertEqual([r["item_id"] for r in ctx.exception.records], ["c1"])
        self.assertIsNotNone(self.cache.get("c1", "jev", request_hash("jev", "xsum")))
        self.assertAlmostEqual(self.meter.spent_usd, 1_000_000 * 0.042 / 1e6)

    def test_normal_cost_stays_below_estimate(self):
        [rec] = self.run_score([item(1)], FakeClient())
        self.assertLess(rec["cost_usd"], estimate_cost(item(1)))

    def test_split_partial_failure_bills_completed_calls(self):
        fake = FakeClient(fail=lambda n: TypeSafeAPIConnectionError("x") if n == 2 else None)
        [rec] = self.run_score([item(1)], fake, split_questions=True)
        self.assertIsNotNone(rec["error"])
        self.assertAlmostEqual(rec["cost_usd"], 100 * 0.042 / 1e6)
        self.assertEqual(rec["input_tokens"], 100)
        self.assertAlmostEqual(self.meter.spent_usd, rec["cost_usd"])
        self.assertAlmostEqual(spent_from_cache(JudgeCache(self.dir / "cache.jsonl")), rec["cost_usd"])

    def test_malformed_response_is_billed(self):
        class Bad(FakeClient):
            def system_one(self, **kw):
                r = super().system_one(**kw)
                del r.answers["task_valid"]
                return r
        fake = Bad()
        [rec] = self.run_score([item(1)], fake)
        self.assertIn("malformed", rec["error"])
        self.assertAlmostEqual(rec["cost_usd"], 100 * 0.042 / 1e6)
        self.assertAlmostEqual(self.meter.spent_usd, rec["cost_usd"])
        self.assertIsNone(rec["p_task_valid"])

    def test_malformed_with_unknown_usage_charges_estimate(self):
        class NoUsage(FakeClient):
            def system_one(self, **kw):
                r = super().system_one(**kw)
                r.usage = SimpleNamespace(input_tokens=None)
                r.answers = {}
                return r
        [rec] = self.run_score([item(1)], NoUsage())
        self.assertIn("malformed", rec["error"])
        self.assertAlmostEqual(rec["cost_usd"], estimate_cost(item(1)))
        self.assertAlmostEqual(self.meter.spent_usd, estimate_cost(item(1)))

    def test_none_noul_is_malformed_not_crash(self):
        fake = FakeClient(noul=[None])
        [rec] = self.run_score([item(1)], fake)
        self.assertIn("malformed", rec["error"])
        self.assertGreater(rec["cost_usd"], 0)
        self.assertEqual(len(self.cache.errors()), 1)

    def test_error_record_carries_request_id(self):
        exc = TypeSafeAPIError(500, "bad", httpx2.Headers({"x-typesafe-request-id": "req-abc"}))
        fake = FakeClient(fail=lambda n: exc)
        [rec] = self.run_score([item(1)], fake)
        self.assertEqual(rec["request_id"], "req-abc")

    def test_split_model_disagreement_is_an_error(self):
        fake = FakeClient(models=["m1", "m1", "m2"])
        [rec] = self.run_score([item(1)], fake, split_questions=True)
        self.assertIn("differs", rec["error"])
        self.assertEqual(rec["resolved_models"], ["m1", "m1", "m2"])
        self.assertIsNone(self.cache.get("c1", "jev", request_hash("jev", "xsum")))
        fake2 = FakeClient(models=["m1"] * 3)
        [ok] = score_with_jev([item(2)], fake2, self.cache, self.meter, split_questions=True)
        self.assertIsNone(ok["error"])
        self.assertEqual(ok["resolved_models"], ["m1"] * 3)

    def test_payload_names_do_not_collide(self):
        fake = FakeClient()
        pdir = self.dir / "payloads"
        a, b = self.run_score([item(1, item_id="a:b"), item(2, item_id="a_b")], fake, payload_dir=pdir)
        self.assertNotEqual(a["payload_path"], b["payload_path"])
        self.assertEqual(len(list(pdir.iterdir())), 2)

    def test_resumed_spend_counts_against_cap(self):
        fake = FakeClient()
        meter = SpendMeter(cap_usd=1.0, spent_usd=1.0)
        with self.assertRaises(SpendCapReached):
            score_with_jev([item(1)], fake, self.cache, meter)
        self.assertEqual(fake.calls, 0)

    def test_estimate_does_not_undercount(self):
        text = "Ünïcödé " * 500
        it = item(1, source=text)
        state_chars = len(json.dumps({"s": text}, ensure_ascii=False))
        self.assertGreater(estimate_cost(it), (state_chars / 3) * 0.042 / 1e6)

    def test_payload_written_with_safe_name(self):
        fake = FakeClient()
        pdir = self.dir / "payloads"
        [rec] = self.run_score([item(1, item_id="xsum:calib:0:x")], fake, payload_dir=pdir)
        path = Path(rec["payload_path"])
        self.assertTrue(path.exists())
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["model"], JEV_MODEL)
        self.assertIn("state", payload)

    def test_split_questions_sends_three_requests(self):
        fake = FakeClient()
        [rec] = self.run_score([item(1)], fake, split_questions=True)
        self.assertEqual(fake.calls, 3)
        self.assertTrue(all(len(k["questions"]) == 1 for k in fake.kwargs))
        self.assertEqual(rec["p_equivalent"], 0.9)
        self.assertEqual(rec["input_tokens"], 300)

    def test_select_items_limit_round_robins_groups(self):
        items = [item(i, kind="known_wrong") for i in range(5)] + \
                [item(10 + i, kind="known_right") for i in range(5)]
        picked = select_items(items, limit=4)
        self.assertEqual(sorted(i["kind"] for i in picked),
                         ["known_right", "known_right", "known_wrong", "known_wrong"])
        self.assertEqual(len(select_items(items, limit=None)), 10)

    def test_select_items_alternates_tasks_on_real_case_mix(self):
        cases = calibration_like_cases()
        picked = select_items(cases, limit=6)
        tasks = [c["task"] for c in picked]
        self.assertEqual(tasks.count("xsum"), 3)
        self.assertEqual(tasks.count("wmt14"), 3)
        for task in ("xsum", "wmt14"):  # within a task, different (kind, fault) groups first
            groups = [(c["kind"], c["fault_type"]) for c in picked if c["task"] == task]
            self.assertEqual(len(set(groups)), 3)
        self.assertEqual(picked, [c for c in cases if c in picked])  # input order kept
        every = select_items(cases, limit=14)
        self.assertEqual(len({(c["task"], c["kind"], c["fault_type"]) for c in every}), 14)
        self.assertEqual(len(select_items(cases, limit=1000)), len(cases))


# Per-cell counts of runs/p14-calibration-set-v1/cases.jsonl (seed 20261202), in the
# order build_calibration_set emits them: per input, the faults then identity and surface.
REAL_MIX = {
    "xsum": {"number_change": 4, "negation_flip": 43, "entity_swap": 40,
             "borrowed_sentence": 50, "dropped_clause": 5},
    "wmt14": {"number_change": 23, "negation_flip": 30, "entity_swap": 32,
              "borrowed_sentence": 50, "dropped_clause": 13},
}


def calibration_like_cases():
    cases = []
    for task in ("xsum", "wmt14"):
        for n in range(50):
            for fault, count in REAL_MIX[task].items():
                if n < count:
                    cases.append({"item_id": f"{task}:calib:{n}:known_wrong:{fault}", "task": task,
                                  "input_id": n, "kind": "known_wrong", "fault_type": fault})
            for fault in ("identity", "surface"):
                cases.append({"item_id": f"{task}:calib:{n}:known_right:{fault}", "task": task,
                              "input_id": n, "kind": "known_right", "fault_type": fault})
    return cases


class RequestIdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = JudgeCache(Path(self.tmp.name) / "cache.jsonl")
        self.meter = SpendMeter(cap_usd=10.0)

    def test_missing_request_id_header_is_recorded_not_raised(self):
        class NoHeader(FakeClient):
            def system_one(self, **kw):
                r = super().system_one(**kw)

                class Response:
                    model, answers, usage = r.model, r.answers, r.usage

                    @property
                    def request_id(self):
                        raise TypeSafeError("The response did not include a request ID.")
                return Response()

        [rec] = score_with_jev([item(1)], NoHeader(), self.cache, self.meter)
        self.assertIsNone(rec["error"])
        self.assertIsNone(rec["request_id"])
        self.assertEqual(rec["p_task_valid"], 0.8)
        self.assertAlmostEqual(rec["cost_usd"], 100 * 0.042 / 1e6)
        self.assertAlmostEqual(self.meter.spent_usd, rec["cost_usd"])
        self.assertIsNotNone(self.cache.get("c1", "jev", request_hash("jev", "xsum")))

    def test_sdk_error_while_parsing_is_malformed_and_billed(self):
        class BadModel(FakeClient):
            def system_one(self, **kw):
                r = super().system_one(**kw)

                class Response:
                    answers, usage, request_id = r.answers, r.usage, "req"

                    @property
                    def model(self):
                        raise TypeSafeError("no model")
                return Response()

        [rec] = score_with_jev([item(1)], BadModel(), self.cache, self.meter)
        self.assertIn("malformed", rec["error"])
        self.assertAlmostEqual(rec["cost_usd"], 100 * 0.042 / 1e6)
        self.assertAlmostEqual(spent_from_cache(JudgeCache(self.cache.path)), rec["cost_usd"])

    def test_response_validation_error_is_billed_at_estimate(self):
        exc = TypeSafeAPIResponseValidationError(200, {}, httpx2.Headers(), "answers")
        [rec] = score_with_jev([item(1)], FakeClient(fail=lambda n: exc), self.cache, self.meter)
        self.assertIsNotNone(rec["error"])
        self.assertAlmostEqual(rec["cost_usd"], estimate_cost(item(1)))
        self.assertAlmostEqual(self.meter.spent_usd, rec["cost_usd"])


def frozen_protocol(high=0.7, low=0.3):
    from semantic_protocol import JUDGES, TASKS, protocol_hash
    return {"high": high, "low": low, "protocol_hash": protocol_hash(high, low),
            "request_hash": {j: {t: request_hash(j, t) for t in TASKS} for j in JUDGES}}


def pilot_items():
    return [item(n, task=t, item_id=f"{t}:test:{n // 2}:candidate:{n % 2}", input_id=n // 2,
                 candidate_rank=n % 2, dedupe_key=f"{t}{n}")
            for t in ("xsum", "wmt14") for n in range(4)]


class JevPatched:
    """Point judge_jev at a temp root, fake items and a fake client; restore on exit."""

    def __init__(self, root, client=None, pilot=None, calibration=None, protocol=None):
        self.root = Path(root)
        self.calls = []
        stages = {"pilot": pilot if pilot is not None else pilot_items(),
                  "calibration": calibration if calibration is not None else []}

        def load(stage, tasks, **kw):
            self.calls.append((stage, tuple(tasks), kw))
            return [dict(i) for i in stages[stage] if i["task"] in tasks]

        def make():
            if client is None:
                raise AssertionError("no client may be built")
            return client

        proto_path = self.root / "configs" / "phase1" / "semantic-protocol.json"
        if protocol is not None:
            proto_path.parent.mkdir(parents=True, exist_ok=True)
            proto_path.write_text(json.dumps(protocol), encoding="utf-8")
        self.targets = [("ROOT", self.root), ("load_items", load), ("make_client", make),
                        ("PROTOCOL_PATH", proto_path)]

    def __enter__(self):
        self.saved = [(n, getattr(judge_jev, n)) for n, _ in self.targets]
        for n, v in self.targets:
            setattr(judge_jev, n, v)
        return self

    def __exit__(self, *exc):
        for n, v in self.saved:
            setattr(judge_jev, n, v)


def run_jev(argv):
    import contextlib
    import io
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = judge_jev.main(argv)
    return code, out.getvalue(), err.getvalue()


class FreezeGuardCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def argv(self, *extra, items="pilot", task="both"):
        return ["--items", items, "--task", task, "--out", "runs/p14-jev-t", "--cap-usd", "1", *extra]

    def test_pilot_refused_without_protocol_before_loading_or_calling(self):
        with JevPatched(self.tmp.name) as p:
            code, out, err = run_jev(self.argv())
        self.assertEqual(code, 2)
        self.assertIn("refusing to score held-out pilot items", err)
        self.assertIn("not found", err)
        self.assertEqual(p.calls, [])
        self.assertFalse((Path(self.tmp.name) / "runs").exists())

    def test_pilot_dry_run_warns_and_continues(self):
        with JevPatched(self.tmp.name):
            code, out, err = run_jev(self.argv("--dry-run"))
        self.assertEqual(code, 0)
        self.assertIn("WARNING: the freeze guard would refuse a real run", err)
        self.assertIn("items=8", out)

    def test_pilot_refused_on_protocol_or_request_hash_mismatch(self):
        bad_hash = dict(frozen_protocol(), protocol_hash="deadbeef")
        stale = frozen_protocol()
        stale["request_hash"]["jev"]["xsum"] = "0" * 64
        for proto, task, needle in ((bad_hash, "both", "protocol_hash"),
                                    (stale, "xsum", "request_hash[jev]"),
                                    (stale, "both", "request_hash[jev]")):
            with JevPatched(self.tmp.name, protocol=proto):
                code, _, err = run_jev(self.argv(task=task))
            self.assertEqual(code, 2, (task, needle))
            self.assertIn(needle, err)

    def test_pilot_allowed_with_matching_protocol_for_scored_tasks(self):
        stale = frozen_protocol()
        stale["request_hash"]["jev"]["xsum"] = "0" * 64  # xsum not scored here
        fake = FakeClient(model=JEV_MODEL)
        with JevPatched(self.tmp.name, client=fake, protocol=stale):
            code, out, err = run_jev(self.argv(task="wmt14"))
        self.assertEqual(code, 0, err)
        self.assertEqual(fake.calls, 4)
        self.assertNotIn("WARNING", err)

    def test_calibration_is_not_gated(self):
        cases = [item(n, task="wmt14", kind="known_right", fault_type="identity") for n in range(2)]
        with JevPatched(self.tmp.name, calibration=cases):
            code, out, err = run_jev(self.argv("--dry-run", items="calibration"))
        self.assertEqual(code, 0)
        self.assertNotIn("freeze guard", err)


def read_records(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


class MainTest(unittest.TestCase):
    """judge_jev.main end to end with fakes: --out, --limit, --split-questions, dry-run, stage view."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cases = [item(n, task=t, item_id=f"{t}:calib:{n}:{k}:{f}", kind=k, fault_type=f,
                           dedupe_key=None)
                      for t in ("xsum", "wmt14") for n in range(2)
                      for k, f in (("known_wrong", "negation_flip"), ("known_right", "identity"))]
        self.out = self.root / "runs" / "p14-jev-cal-t"

    def jev(self, *extra, client=None, dry=False):
        argv = ["--items", "calibration", "--out", "runs/p14-jev-cal-t", "--cap-usd", "1", *extra]
        if dry:
            argv.append("--dry-run")
        with JevPatched(self.root, client=client, calibration=self.cases):
            return run_jev(argv)

    def test_dry_run_prints_summary_and_lists_limited_items_without_writing(self):
        code, out, err = self.jev("--task", "both", "--limit", "2", dry=True)
        self.assertEqual(code, 0, err)
        self.assertIn("items=2 skipped=0 unique_texts=2 cached=0 to_send=2", out)
        listed = [l for l in out.splitlines() if l.strip().startswith("item ")]
        self.assertEqual(sorted(l.split()[2] for l in listed), ["task=wmt14", "task=xsum"])
        self.assertFalse(self.out.exists())

    def test_positive_out_writes_cache_payloads_and_stage_records(self):
        fake = FakeClient(model=JEV_MODEL)
        code, out, err = self.jev("--task", "both", client=fake)
        self.assertEqual(code, 0, err)
        self.assertEqual(fake.calls, 8)
        self.assertTrue((self.out / "cache.jsonl").is_file())
        self.assertEqual(len(list((self.out / "payloads").iterdir())), 8)
        recs = read_records(self.out / "records.jsonl")
        self.assertEqual([r["item_id"] for r in recs], [c["item_id"] for c in self.cases])

    def test_per_task_and_limit_runs_never_shrink_the_stage_view(self):
        fake = FakeClient(model=JEV_MODEL)
        self.assertEqual(self.jev("--task", "xsum", client=fake)[0], 0)
        self.assertEqual(len(read_records(self.out / "records.jsonl")), 4)
        self.assertEqual(self.jev("--task", "wmt14", "--limit", "1", client=fake)[0], 0)
        recs = read_records(self.out / "records.jsonl")
        self.assertEqual([r["task"] for r in recs], ["xsum"] * 4 + ["wmt14"])
        self.assertEqual(self.jev("--task", "xsum", "--limit", "1", client=fake)[0], 0)
        self.assertEqual(len(read_records(self.out / "records.jsonl")), 5)
        self.assertEqual(fake.calls, 5)  # cached items were not resent

    def test_stage_view_keeps_latest_success_over_error(self):
        flaky = FakeClient(model=JEV_MODEL, fail=lambda n: TypeSafeAPIConnectionError("x") if n == 1 else None)
        self.jev("--task", "xsum", "--limit", "1", client=flaky)
        [rec] = read_records(self.out / "records.jsonl")
        self.assertIsNotNone(rec["error"])
        self.jev("--task", "xsum", "--limit", "1", client=flaky)
        [rec] = read_records(self.out / "records.jsonl")
        self.assertIsNone(rec["error"])

    def test_split_questions_uses_its_own_cache_and_view(self):
        fake = FakeClient(model=JEV_MODEL)
        code, _, err = self.jev("--task", "wmt14", "--limit", "1", "--split-questions", client=fake)
        self.assertEqual(code, 0, err)
        self.assertEqual(fake.calls, 3)
        self.assertTrue((self.out / "cache-split.jsonl").is_file())
        self.assertFalse((self.out / "cache.jsonl").exists())
        [rec] = read_records(self.out / "records-split.jsonl")
        self.assertTrue(rec["split_questions"])
        self.assertFalse((self.out / "records.jsonl").exists())

    def test_skipped_items_keep_skip_records_in_stage_view(self):
        self.cases[0]["skip_reason"] = "generation_error"
        fake = FakeClient(model=JEV_MODEL)
        self.assertEqual(self.jev("--task", "wmt14", client=fake)[0], 0)
        recs = read_records(self.out / "records.jsonl")
        self.assertEqual(recs[0]["item_id"], self.cases[0]["item_id"])
        self.assertEqual(recs[0]["skip_reason"], "generation_error")
        self.assertEqual(len(recs), 5)

    def test_failed_rebuild_does_not_mask_the_original_error(self):
        fake = FakeClient(model=JEV_MODEL,
                          fail=lambda n: TypeSafeAuthenticationError(401, "nope", httpx2.Headers()))
        with JevPatched(self.root, client=fake, calibration=self.cases) as p:
            original = judge_jev.load_items

            def load(stage, tasks, ids_only=False):
                if ids_only:
                    raise ValueError("rebuild failed")
                return original(stage, tasks)
            judge_jev.load_items = load
            with self.assertRaises(TypeSafeAuthenticationError):
                run_jev(["--items", "calibration", "--task", "both", "--out", "runs/p14-jev-cal-t",
                         "--cap-usd", "1"])

    def test_limit_must_be_positive(self):
        self.assertEqual(self.jev("--task", "both", "--limit", "0", dry=True)[0], 2)


class CliTest(unittest.TestCase):
    def test_out_outside_p14_is_refused(self):
        for bad in ("runs/p13-x", "runs/p12-jev", "elsewhere/p14-x", "runs/other"):
            rc = judge_jev.main(["--items", "calibration", "--task", "xsum", "--out", bad,
                                 "--cap-usd", "1", "--dry-run"])
            self.assertEqual(rc, 2, bad)

    def test_resolve_out(self):
        ok = judge_jev.resolve_out("runs/p14-jev-x")
        self.assertEqual(ok, (judge_jev.ROOT / "runs" / "p14-jev-x").resolve())
        self.assertIsNotNone(judge_jev.resolve_out(str(judge_jev.ROOT / "runs" / "p14-a" / "sub")))
        outside = Path(tempfile.gettempdir()) / "runs" / "p14-x"
        self.assertIsNone(judge_jev.resolve_out(str(outside)))
        self.assertIsNone(judge_jev.resolve_out("runs/p14-x/../p13-y"))


if __name__ == "__main__":
    unittest.main()
