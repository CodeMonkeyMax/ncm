import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from typesafe_sdk import TypeSafeAPIConnectionError, TypeSafeAPIError, TypeSafeAuthenticationError

from judge_cache import JudgeCache, SpendCapReached, SpendMeter
import judge_jev
from judge_jev import estimate_cost, score_with_jev, select_items
from semantic_protocol import JEV_MODEL, request_hash


def item(n, task="xsum", **extra):
    base = {"item_id": f"c{n}", "task": task, "input_id": n, "candidate_rank": n,
            "instructions": "summarize", "source": f"source {n}", "reference": f"ref {n}",
            "candidate": f"cand {n}", "skip_reason": None, "dedupe_key": f"k{n}"}
    base.update(extra)
    return base


class FakeClient:
    def __init__(self, tokens=1000, fail=None, model="jev-1.14.0-resolved"):
        self.calls = 0
        self.kwargs = []
        self.tokens = tokens
        self.fail = fail  # callable(call_number) -> exception or None
        self.model = model

    def system_one(self, *, state, questions, model=None):
        self.calls += 1
        self.kwargs.append({"state": state, "questions": questions, "model": model})
        if self.fail:
            exc = self.fail(self.calls)
            if exc:
                raise exc
        values = {"equivalent": 0.9, "task_valid": 0.8, "material_error": 0.1}
        answers = {q: SimpleNamespace(noul=values[q]) for q in questions}
        return SimpleNamespace(model=self.model, answers=answers,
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
        self.assertEqual(rec["input_tokens"], 1000)
        self.assertAlmostEqual(rec["cost_usd"], 1000 * 0.042 / 1e6)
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
        meter = SpendMeter(cap_usd=one * 1.5)
        with self.assertRaises(SpendCapReached) as ctx:
            score_with_jev([item(1), item(2)], fake, self.cache, meter)
        self.assertEqual(fake.calls, 1)
        self.assertEqual([r["item_id"] for r in ctx.exception.records], ["c1"])
        self.assertIsNotNone(self.cache.get("c1", "jev", request_hash("jev", "xsum")))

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
        self.assertEqual(rec["input_tokens"], 3000)

    def test_select_items_limit_round_robins_groups(self):
        items = [item(i, kind="known_wrong") for i in range(5)] + \
                [item(10 + i, kind="known_right") for i in range(5)]
        picked = select_items(items, limit=4)
        self.assertEqual(sorted(i["kind"] for i in picked),
                         ["known_right", "known_right", "known_wrong", "known_wrong"])
        self.assertEqual(len(select_items(items, limit=None)), 10)


class CliTest(unittest.TestCase):
    def test_out_outside_p14_is_refused(self):
        for bad in ("runs/p13-x", "runs/p12-jev", "elsewhere/p14-x", "runs/other"):
            rc = judge_jev.main(["--items", "calibration", "--task", "xsum", "--out", bad,
                                 "--cap-usd", "1", "--dry-run"])
            self.assertEqual(rc, 2, bad)


if __name__ == "__main__":
    unittest.main()
