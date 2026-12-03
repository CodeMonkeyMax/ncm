import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from judge_cache import JudgeCache, SpendCapReached, SpendMeter, jev_cost, second_cost, spent_from_cache


def rec(item="a", judge="jev", h="h", error=None, cost=0.0, **extra):
    return {"item_id": item, "judge": judge, "request_hash": h, "error": error, "cost_usd": cost, **extra}


class JudgeCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "sub" / "cache.jsonl"
        self.cache = JudgeCache(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def test_error_record_is_not_returned_as_answer(self):
        self.cache.put(rec(error="429", decision=None))
        self.assertIsNone(self.cache.get("a", "jev", "h"))
        self.assertEqual(len(self.cache.errors()), 1)

    def test_success_after_error_wins_and_survives_reload(self):
        self.cache.put(rec(error="429", decision=None))
        self.cache.put(rec(decision="pass", cost=0.01))
        self.assertEqual(self.cache.get("a", "jev", "h")["decision"], "pass")
        self.assertEqual(JudgeCache(self.path).get("a", "jev", "h")["decision"], "pass")
        self.assertEqual(self.cache.errors(), [])

    def test_latest_prefers_success_then_latest_error(self):
        self.assertIsNone(self.cache.latest("a", "jev", "h"))
        self.cache.put(rec(error="first"))
        self.cache.put(rec(error="second"))
        self.assertEqual(self.cache.latest("a", "jev", "h")["error"], "second")
        self.cache.put(rec(decision="pass"))
        self.cache.put(rec(error="third"))
        reloaded = JudgeCache(self.path)
        self.assertEqual(reloaded.latest("a", "jev", "h")["decision"], "pass")
        self.assertEqual(reloaded.keys(), [("a", "jev", "h")])

    def test_stage_view_covers_full_item_set_in_item_order(self):
        from judge_cache import stage_view
        items = [{"item_id": i, "task": "t", "skip_reason": None} for i in ("a", "b", "c", "d", "e")]
        items[3]["skip_reason"] = "generation_error"
        self.cache.put(rec("b", error="e1"))
        self.cache.put(rec("b", error="e2"))                 # b: latest error
        self.cache.put(rec("a", decision="pass"))
        self.cache.put(rec("a", error="later"))              # a: success wins over a later error
        self.cache.put(rec("c", h="old", decision="pass"))   # c: only an old-hash record
        self.cache.put(rec("x", decision="pass"))            # not in the stage
        self.cache.put(rec("a", judge="second", decision="fail"))
        rows = stage_view(self.cache, items, "jev", lambda i: "h",
                          skip_record=lambda i: {"item_id": i["item_id"], "skip_reason": i["skip_reason"]})
        self.assertEqual([r["item_id"] for r in rows], ["a", "b", "c", "d"])  # e never seen
        self.assertEqual(rows[0]["decision"], "pass")
        self.assertEqual(rows[1]["error"], "e2")
        self.assertEqual(rows[2]["request_hash"], "old")
        self.assertEqual(rows[3]["skip_reason"], "generation_error")
        self.assertEqual(rows, stage_view(JudgeCache(self.path), items, "jev", lambda i: "h",
                                          skip_record=lambda i: {"item_id": i["item_id"],
                                                                 "skip_reason": i["skip_reason"]}))

    def test_later_error_does_not_hide_success(self):
        self.cache.put(rec(decision="pass"))
        self.cache.put(rec(error="boom"))
        reloaded = JudgeCache(self.path)
        self.assertEqual(reloaded.get("a", "jev", "h")["decision"], "pass")
        self.assertEqual(reloaded.errors(), [])

    def test_success_without_decision_field_is_success(self):
        self.cache.put(rec(p_task_valid=0.9))
        self.assertEqual(self.cache.get("a", "jev", "h")["p_task_valid"], 0.9)

    def test_latest_success_wins(self):
        self.cache.put(rec(decision="fail"))
        self.cache.put(rec(decision="pass"))
        self.assertEqual(self.cache.get("a", "jev", "h")["decision"], "pass")

    def test_errors_returns_latest_error_per_key(self):
        self.cache.put(rec(error="first"))
        self.cache.put(rec(error="second"))
        self.cache.put(rec(item="b", error="x"))
        errs = {e["item_id"]: e["error"] for e in self.cache.errors()}
        self.assertEqual(errs, {"a": "second", "b": "x"})

    def test_different_request_hash_misses(self):
        self.cache.put(rec(decision="pass"))
        self.assertIsNone(self.cache.get("a", "jev", "other"))
        self.assertIsNone(self.cache.get("a", "opus", "h"))
        self.assertIsNone(self.cache.get("b", "jev", "h"))

    def test_put_writes_one_utf8_line_per_record(self):
        self.cache.put(rec(text="caf\u00e9 \u4e2d"))
        self.cache.put(rec(item="b"))
        raw = self.path.read_bytes().decode("utf-8")
        self.assertIn("caf\u00e9 \u4e2d", raw)
        self.assertEqual(len(raw.splitlines()), 2)
        self.assertTrue(raw.endswith("\n"))

    def test_truncated_last_line_is_ignored_with_warning(self):
        self.cache.put(rec(decision="pass"))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write('{"item_id": "b", "judge": "jev", "requ')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reloaded = JudgeCache(self.path)
        self.assertTrue(any("line 2" in str(w.message) for w in caught))
        self.assertEqual(reloaded.get("a", "jev", "h")["decision"], "pass")

    def test_put_after_truncated_tail_keeps_new_record_on_own_line(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write('{"item_id": "b", "jud')
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cache = JudgeCache(self.path)
            cache.put(rec(decision="pass"))
            reloaded = JudgeCache(self.path)
        self.assertEqual(reloaded.get("a", "jev", "h")["decision"], "pass")

    def test_malformed_middle_line_raises_with_line_number(self):
        self.path.write_text(json.dumps(rec()) + "\nnot json\n" + json.dumps(rec(item="b")) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            JudgeCache(self.path)

    def test_valid_unterminated_last_record_survives_next_put(self):
        self.path.write_text(json.dumps(rec(decision="pass")), encoding="utf-8")
        cache = JudgeCache(self.path)
        cache.put(rec(item="b", decision="fail"))
        reloaded = JudgeCache(self.path)
        self.assertEqual(reloaded.get("a", "jev", "h")["decision"], "pass")
        self.assertEqual(reloaded.get("b", "jev", "h")["decision"], "fail")
        self.assertEqual(len(self.path.read_text(encoding="utf-8").splitlines()), 2)

    def test_terminated_invalid_last_line_raises(self):
        self.path.write_text(json.dumps(rec()) + "\n{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            JudgeCache(self.path)

    def test_unterminated_invalid_last_line_is_fragment(self):
        self.path.write_text(json.dumps(rec()) + "\n{bad json}", encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            JudgeCache(self.path)
        self.assertTrue(caught)

    def test_non_numeric_cost_rejected_before_write(self):
        for bad in ("0.1", True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.cache.put(rec(cost=bad))
        self.assertFalse(self.path.exists())
        self.assertEqual(self.cache.errors(), [])
        self.assertEqual(spent_from_cache(self.cache), 0.0)

    def test_missing_file_is_empty(self):
        self.assertIsNone(self.cache.get("a", "jev", "h"))
        self.assertEqual(self.cache.errors(), [])


class CostTests(unittest.TestCase):
    def test_prices(self):
        self.assertAlmostEqual(jev_cost(1_000_000), 0.042)
        self.assertAlmostEqual(second_cost(1_000_000, 100_000), 2.0 + 1.0)
        self.assertEqual(jev_cost(0), 0)


class SpendMeterTests(unittest.TestCase):
    def test_meter_blocks_estimate_over_remaining(self):
        meter = SpendMeter(1.0, spent_usd=0.9)
        self.assertFalse(meter.can_afford(0.2))
        self.assertTrue(meter.can_afford(0.1))

    def test_exact_cap_is_affordable_despite_float_error(self):
        meter = SpendMeter(1.0)
        meter.add(0.1)
        meter.add(0.2)
        self.assertTrue(meter.can_afford(0.7))
        self.assertFalse(meter.can_afford(0.7001))

    def test_add_and_remaining(self):
        meter = SpendMeter(1.0)
        meter.add(0.25)
        self.assertAlmostEqual(meter.remaining, 0.75)
        meter.add(1.0)
        self.assertAlmostEqual(meter.remaining, -0.25)

    def test_meter_rejects_negative_and_nan(self):
        meter = SpendMeter(1.0)
        for bad in (-0.01, float("nan")):
            with self.assertRaises(ValueError):
                meter.add(bad)
            with self.assertRaises(ValueError):
                meter.can_afford(bad)
        self.assertEqual(meter.remaining, 1.0)

    def test_cap_reached_is_runtime_error(self):
        self.assertTrue(issubclass(SpendCapReached, RuntimeError))

    def test_resumed_meter_counts_prior_spend(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = JudgeCache(Path(tmp) / "c.jsonl")
            cache.put(rec(decision="pass", cost=0.3))
            cache.put(rec(item="b", error="500", cost=0.1))
            cache.put(rec(item="c", cost=None))
            cache.put({"item_id": "d", "judge": "jev", "request_hash": "h", "error": None})
            self.assertAlmostEqual(spent_from_cache(cache), 0.4)
            meter = SpendMeter(0.5, spent_usd=spent_from_cache(JudgeCache(Path(tmp) / "c.jsonl")))
            self.assertFalse(meter.can_afford(0.2))
            self.assertTrue(meter.can_afford(0.1))


if __name__ == "__main__":
    unittest.main()
