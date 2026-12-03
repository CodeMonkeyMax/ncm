import sys
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from semantic_protocol import (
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


class HashTests(unittest.TestCase):
    def test_request_hash_ignores_thresholds_protocol_hash_does_not(self):
        self.assertEqual(request_hash("jev", "xsum"), request_hash("jev", "xsum"))
        self.assertNotEqual(request_hash("jev", "xsum"), request_hash("jev", "wmt14"))
        self.assertNotEqual(request_hash("jev", "xsum"), request_hash("second", "xsum"))
        self.assertNotEqual(protocol_hash(0.7, 0.3), protocol_hash(0.8, 0.3))
        self.assertEqual(protocol_hash(DEFAULT_HIGH, DEFAULT_LOW), protocol_hash(0.7, 0.3))

    def test_second_hash_depends_on_effort_and_max_tokens(self):
        self.assertEqual((SECOND_EFFORT, SECOND_MAX_TOKENS), ("medium", 4000))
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
