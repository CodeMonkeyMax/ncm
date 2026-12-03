import sys
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import json
import tempfile

from semantic_protocol import (
    JUDGES, TASKS, check_thresholds, load_frozen_protocol,
    SECOND_EFFORT, SECOND_MAX_TOKENS,
    DEFAULT_HIGH, DEFAULT_LOW, JEV_MODEL, SECOND_JUDGE_SCHEMA, SECOND_MODEL,
    decide_jev, decide_second, jev_questions, jev_state, protocol_hash,
    request_hash, second_judge_messages,
)

ITEM = {"task": "xsum", "instructions": "One sentence.", "source": "SRC", "reference": "REF",
        "candidate": "CAND", "extra": "ignored"}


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
        self.assertEqual(decide_second(a("unsure", "yes")), "fail")
        self.assertEqual(decide_second(a("no", "unsure")), "fail")


class ThresholdOrderTests(unittest.TestCase):
    def test_low_not_below_high_raises(self):
        for high, low in ((0.3, 0.7), (0.5, 0.5)):
            with self.assertRaises(ValueError):
                decide_jev(0.9, 0.1, high, low)
            with self.assertRaises(ValueError):
                protocol_hash(high, low)
        for bad in (None, "0.7", True, float("nan")):
            with self.assertRaises(ValueError):
                check_thresholds(bad, 0.3)
        check_thresholds(0.7, 0.3)


def frozen(high=0.7, low=0.3):
    return {"high": high, "low": low, "protocol_hash": protocol_hash(high, low),
            "request_hash": {j: {t: request_hash(j, t) for t in TASKS} for j in JUDGES}}


class FreezeGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "semantic-protocol.json"

    def guard(self, proto, judge="jev", tasks=TASKS):
        if proto is not None:
            self.path.write_text(json.dumps(proto), encoding="utf-8")
        return load_frozen_protocol(self.path, judge, tasks)

    def test_valid_protocol_passes(self):
        proto, problem = self.guard(frozen())
        self.assertIsNone(problem)
        self.assertEqual(proto["high"], 0.7)

    def test_missing_file_refuses(self):
        proto, problem = self.guard(None)
        self.assertIsNone(proto)
        self.assertIn("not found", problem)

    def test_protocol_hash_mismatch_refuses(self):
        proto = dict(frozen(), protocol_hash="deadbeef")
        self.assertIn("protocol_hash", self.guard(proto)[1])

    def test_request_hash_checked_only_for_named_judge_and_tasks(self):
        proto = frozen()
        proto["request_hash"]["second"]["wmt14"] = "0" * 64
        self.assertIsNone(self.guard(proto, "jev")[1])
        self.assertIsNone(self.guard(proto, "second", ["xsum"])[1])
        problem = self.guard(proto, "second", ["xsum", "wmt14"])[1]
        self.assertIn("request_hash[second]", problem)
        self.assertIn("wmt14", problem)
        del proto["request_hash"]
        self.assertIsNotNone(self.guard(proto, "jev")[1])

    def test_bad_thresholds_refuse(self):
        proto = frozen()
        proto["low"] = 0.9
        proto2, problem = self.guard(proto)
        self.assertIsNone(proto2)
        self.assertIn("below high", problem)


class HashTests(unittest.TestCase):
    def test_request_hash_ignores_thresholds_protocol_hash_does_not(self):
        self.assertEqual(request_hash("jev", "xsum"), request_hash("jev", "xsum"))
        self.assertNotEqual(request_hash("jev", "xsum"), request_hash("jev", "wmt14"))
        self.assertNotEqual(request_hash("jev", "xsum"), request_hash("second", "xsum"))
        self.assertNotEqual(protocol_hash(0.7, 0.3), protocol_hash(0.8, 0.3))
        self.assertEqual(protocol_hash(DEFAULT_HIGH, DEFAULT_LOW), protocol_hash(0.7, 0.3))

    def test_second_hash_depends_on_effort_and_max_tokens(self):
        self.assertEqual((SECOND_EFFORT, SECOND_MAX_TOKENS), ("medium", 1000))
        base = request_hash("second", "xsum")
        with mock.patch("semantic_protocol.SECOND_EFFORT", "high"):
            self.assertNotEqual(request_hash("second", "xsum"), base)
        with mock.patch("semantic_protocol.SECOND_MAX_TOKENS", 5000):
            self.assertNotEqual(request_hash("second", "xsum"), base)
        self.assertEqual(request_hash("second", "xsum"), base)

    def test_jev_hash_depends_on_state_keys(self):
        base = request_hash("jev", "xsum")
        with mock.patch("semantic_protocol._STATE_KEYS", ("task", "source", "candidate")):
            self.assertNotEqual(request_hash("jev", "xsum"), base)
        self.assertEqual(request_hash("jev", "xsum"), base)

    def test_second_prompt_includes_criteria(self):
        q = jev_questions("wmt14")["material_error"]
        text = second_judge_messages(dict(ITEM, task="wmt14"))[0]["content"]
        self.assertIn(q.criteria["true"], text)
        self.assertIn(q.criteria["false"], text)

    def test_unknown_judge_or_task_rejected(self):
        with self.assertRaises(ValueError):
            request_hash("other", "xsum")
        with self.assertRaises(ValueError):
            jev_questions("sudoku")

    def test_questions_have_criteria_and_fixed_ids(self):
        for task in ("xsum", "wmt14"):
            questions = jev_questions(task)
            self.assertEqual(set(questions), {"equivalent", "task_valid", "material_error"})
            for noul in questions.values():
                self.assertTrue(noul.criteria["true"] and noul.criteria["false"])
        self.assertIn("summary", jev_questions("xsum")["task_valid"].instructions)
        self.assertIn("translation", jev_questions("wmt14")["task_valid"].instructions)


class PayloadTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(JEV_MODEL, "jev-1.14.0")
        self.assertEqual(SECOND_MODEL, "claude-opus-5-5")

    def test_jev_state_keys(self):
        self.assertEqual(jev_state(ITEM), {"task": "xsum", "instructions": "One sentence.",
                                           "source": "SRC", "reference": "REF", "candidate": "CAND"})

    def test_second_judge_messages_contain_fields(self):
        messages = second_judge_messages(ITEM)
        self.assertEqual([m["role"] for m in messages], ["user"])
        text = messages[0]["content"]
        for part in ("SRC", "REF", "CAND", "One sentence.", "unsure"):
            self.assertIn(part, text)

    def test_item_text_with_braces_is_not_resubstituted(self):
        item = dict(ITEM, source="has {reference} inside", reference="REFTEXT")
        text = second_judge_messages(item)[0]["content"]
        self.assertIn("has {reference} inside", text)
        self.assertIn("REFTEXT", text)

    def test_schema_shape(self):
        self.assertFalse(SECOND_JUDGE_SCHEMA["additionalProperties"])
        keys = {"equivalent", "task_valid", "material_error"}
        self.assertEqual(set(SECOND_JUDGE_SCHEMA["properties"]), keys)
        self.assertEqual(set(SECOND_JUDGE_SCHEMA["required"]), keys)
        for prop in SECOND_JUDGE_SCHEMA["properties"].values():
            self.assertFalse(prop["additionalProperties"])
            self.assertEqual(set(prop["required"]), {"answer", "reason"})
            self.assertEqual(prop["properties"]["answer"]["enum"], ["yes", "no", "unsure"])


if __name__ == "__main__":
    unittest.main()
