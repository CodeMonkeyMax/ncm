import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_calibration_set
from build_calibration_set import FAULT_TYPES, SENTENCE_END, make_cases, make_cases_with_skips

ROWS = [
    {"input_id": 0, "source": "Sales rose.", "reference": "Sales at Acme Corp rose 12% in 2015, and the firm is pleased with the result overall."},
    {"input_id": 1, "source": "Council news.", "reference": "The council has approved plans for a new school in Leeds. Work starts next year."},
    {"input_id": 2, "source": "Football.", "reference": "Manchester United did not win the match, which ended in a draw at Old Trafford."},
]
OTHER = {"input_id": 9, "source": "Other.", "reference": "Police in Glasgow said the man was arrested."}


def by_fault(cases, fault):
    return [c for c in cases if c["fault_type"] == fault]


class CalibrationSetTests(unittest.TestCase):
    def test_cases_are_deterministic(self):
        self.assertEqual(make_cases("xsum", ROWS, 7), make_cases("xsum", ROWS, 7))

    def test_known_wrong_differs_from_reference(self):
        cases = make_cases("xsum", ROWS, 7)
        self.assertTrue(any(c["kind"] == "known_wrong" for c in cases))
        for case in cases:
            if case["kind"] == "known_wrong":
                self.assertNotEqual(case["candidate"], case["reference"])
                self.assertIn(case["fault_type"], FAULT_TYPES)

    def test_case_fields_and_item_id(self):
        rows = [dict(ROWS[0], instructions="summarize")] + ROWS[1:]
        case = make_cases("xsum", rows, 7)[0]
        self.assertEqual(
            case["item_id"],
            f"xsum:calib:{case['input_id']}:{case['kind']}:{case['fault_type']}",
        )
        for key in ("task", "input_id", "kind", "fault_type", "instructions", "source", "reference", "candidate", "skip_reason"):
            self.assertIn(key, case)
        self.assertIsNone(case["skip_reason"])
        self.assertEqual(case["instructions"], "summarize")

    def test_number_change_changes_a_number(self):
        row = {"input_id": 0, "source": "s", "reference": "Sales rose 12% in 2015."}
        case = by_fault(make_cases("xsum", [row, OTHER], 7), "number_change")[0]
        self.assertNotEqual(re.findall(r"\d+", case["candidate"]), ["12", "2015"])
        self.assertEqual(len(re.findall(r"\d+", case["candidate"])), 2)

    def test_negation_flip_on_sentence_without_negation_adds_not(self):
        row = {"input_id": 0, "source": "s", "reference": "The minister is happy with the plan."}
        case = by_fault(make_cases("xsum", [row, OTHER], 7), "negation_flip")[0]
        self.assertEqual(case["candidate"], "The minister is not happy with the plan.")

    def test_negation_flip_removes_existing_negation(self):
        row = {"input_id": 0, "source": "s", "reference": "The team did not win and it isn't over."}
        case = by_fault(make_cases("xsum", [row, OTHER], 7), "negation_flip")[0]
        self.assertEqual(case["candidate"], "The team did win and it isn't over.")
        row = {"input_id": 0, "source": "s", "reference": "It isn't over."}
        case = by_fault(make_cases("xsum", [row, OTHER], 7), "negation_flip")[0]
        self.assertEqual(case["candidate"], "It is over.")

    def test_negation_flip_after_modal_have(self):
        row = {"input_id": 0, "source": "s", "reference": "He should have been given help."}
        case = by_fault(make_cases("xsum", [row, OTHER], 7), "negation_flip")[0]
        self.assertEqual(case["candidate"], "He should not have been given help.")

    def test_dropped_clause_skipped_when_kept_part_is_short(self):
        row = {"input_id": 0, "source": "s", "reference": "Before last year, no town asked for any proof at all."}
        self.assertNotIn("dropped_clause", {c["fault_type"] for c in make_cases("xsum", [row, OTHER], 7) if c["input_id"] == 0})

    def test_negation_flip_skipped_without_applicable_form(self):
        row = {"input_id": 0, "source": "s", "reference": "Rain fell on Leeds"}
        cases, skips = make_cases_with_skips("xsum", [row, OTHER], 7)
        self.assertNotIn("negation_flip", {c["fault_type"] for c in cases if c["input_id"] == 0})
        self.assertIn("negation_flip", [s["fault_type"] for s in skips if s["input_id"] == 0])

    def test_entity_swap_uses_entity_from_another_reference(self):
        row = {"input_id": 0, "source": "A story about Leeds.", "reference": "Fire hit Leeds on Monday."}
        other = {"input_id": 1, "source": "x", "reference": "Fire hit Leeds on Monday."}
        third = {"input_id": 2, "source": "x", "reference": "Police in Glasgow said it was arson."}
        case = by_fault(make_cases("xsum", [row, other, third], 7), "entity_swap")
        swapped = [c for c in case if c["input_id"] == 0][0]
        self.assertIn("Glasgow", swapped["candidate"])
        self.assertNotIn("Leeds", swapped["candidate"])

    def test_entity_swap_avoids_entities_in_own_source(self):
        row = {"input_id": 0, "source": "Glasgow Leeds", "reference": "Fire hit Leeds on Monday."}
        third = {"input_id": 2, "source": "x", "reference": "Police in Glasgow said it was arson."}
        cases, skips = make_cases_with_skips("xsum", [row, third], 7)
        self.assertEqual([c for c in cases if c["input_id"] == 0 and c["fault_type"] == "entity_swap"], [])

    def test_borrowed_sentence_joins_other_first_sentence_as_a_clause(self):
        # One sentence, so a judge told "one-sentence summary" cannot fail it on length
        # alone: the case tests whether the unsupported claim is caught.
        case = by_fault(make_cases("xsum", [ROWS[2], OTHER], 7), "borrowed_sentence")[0]
        self.assertTrue(case["candidate"].startswith(ROWS[2]["reference"].rstrip()[:-1] + ", and "))
        self.assertTrue(case["candidate"].endswith(", and Police in Glasgow said the man was arrested."))
        self.assertEqual(len(SENTENCE_END.split(case["candidate"])), 1)

    def test_borrowed_sentence_lowercases_a_leading_function_word(self):
        row = {"input_id": 0, "source": "s", "reference": "Sales rose sharply."}
        other = {"input_id": 1, "source": "s", "reference": "The council voted to close the library. It cost a lot."}
        case = by_fault(make_cases("wmt14", [row, other], 7), "borrowed_sentence")[0]
        self.assertEqual(case["candidate"], "Sales rose sharply, and the council voted to close the library.")

    def test_borrowed_sentence_lowercases_words_the_references_use_in_lowercase(self):
        # "As" appears lowercase elsewhere ("as planned"), so it is an ordinary word;
        # "Google" never does, so it stays capitalised.
        rows = [
            {"input_id": 0, "source": "s", "reference": "Work went as planned."},
            {"input_id": 1, "source": "s", "reference": "As a result, prices rose."},
            {"input_id": 2, "source": "s", "reference": "Google hired a new chief."},
        ]
        cases = {c["input_id"]: c for c in by_fault(make_cases("xsum", rows, 7), "borrowed_sentence")}
        for case in cases.values():
            self.assertNotIn(", and As ", case["candidate"])
        google = [c for c in cases.values() if c["candidate"].endswith("Google hired a new chief.")]
        for case in google:
            self.assertIn(", and Google hired", case["candidate"])

    def test_dropped_clause_removes_text_after_last_comma(self):
        case = by_fault(make_cases("xsum", ROWS, 7), "dropped_clause")
        first = [c for c in case if c["input_id"] == 0][0]
        self.assertEqual(first["candidate"], "Sales at Acme Corp rose 12% in 2015.")

    def test_dropped_clause_skipped_for_short_remainder_or_no_comma(self):
        rows = [
            {"input_id": 0, "source": "s", "reference": "No commas here at all."},
            {"input_id": 1, "source": "s", "reference": "He left, too soon."},
        ]
        cases = make_cases("xsum", rows, 7)
        self.assertNotIn("dropped_clause", {c["fault_type"] for c in cases})

    def test_inapplicable_rule_is_skipped_not_faked(self):
        row = {"input_id": 0, "source": "s", "reference": "no numbers here"}
        self.assertNotIn("number_change", {c["fault_type"] for c in make_cases("xsum", [row, OTHER], 7)})

    def test_known_right_includes_identity_and_surface(self):
        cases = make_cases("xsum", ROWS, 7)
        for row in ROWS:
            mine = [c for c in cases if c["input_id"] == row["input_id"] and c["kind"] == "known_right"]
            identity = [c for c in mine if c["fault_type"] == "identity"]
            surface = [c for c in mine if c["fault_type"] == "surface"]
            self.assertEqual(len(identity), 1)
            self.assertEqual(identity[0]["candidate"], row["reference"])
            self.assertEqual(len(surface), 1)
            self.assertNotEqual(surface[0]["candidate"], row["reference"])

    def test_surface_changes_only_first_letter_case_and_final_punctuation(self):
        row = {"input_id": 0, "source": "s", "reference": "The council voted."}
        case = by_fault(make_cases("xsum", [row, OTHER], 7), "surface")[0]
        self.assertEqual(case["candidate"], "the council voted")


    def test_dropped_clause_ignores_thousands_separator_comma(self):
        row = {"input_id": 0, "source": "s", "reference": "Voters earning less than $35,000 a year said they were unable to get the card."}
        cases = make_cases("xsum", [row, OTHER], 7)
        self.assertEqual([c for c in cases if c["input_id"] == 0 and c["fault_type"] == "dropped_clause"], [])
        row = {"input_id": 0, "source": "s", "reference": "Voters earning less than $35,000; many citizens, however, said they were unable to get the card."}
        case = [c for c in make_cases("xsum", [row, OTHER], 7) if c["input_id"] == 0 and c["fault_type"] == "dropped_clause"]
        for c in case:
            self.assertNotRegex(c["candidate"], r"\d$")

    def test_entity_swap_rejects_near_duplicates(self):
        row = {"input_id": 0, "source": "s", "reference": "These measures limit the Hispanic vote in many States."}
        others = [
            {"input_id": 1, "source": "x", "reference": "It affects Hispanics in Ohio."},
            {"input_id": 2, "source": "x", "reference": "Police said the Hispanic Americans acted."},
        ]
        for seed in range(20):
            for c in make_cases("xsum", [row] + others, seed):
                if c["input_id"] == 0 and c["fault_type"] == "entity_swap":
                    self.assertIn("Ohio", c["candidate"])
                    self.assertNotIn("Americans", c["candidate"])
                    self.assertNotIn("Hispanics", c["candidate"])

    def test_entity_swap_rejects_entity_in_own_reference(self):
        row = {"input_id": 0, "source": "s", "reference": "Fire hit Leeds near York on Monday."}
        other = {"input_id": 1, "source": "x", "reference": "Police in York said it was arson."}
        cases = make_cases("xsum", [row, other], 7)
        self.assertEqual([c for c in cases if c["input_id"] == 0 and c["fault_type"] == "entity_swap"], [])

    def test_entities_strip_possessive_and_skip_months_and_first_word(self):
        row = {"input_id": 0, "source": "s", "reference": "In March the Leeds's team won."}
        other = {"input_id": 1, "source": "x", "reference": "Fire hit Glasgow's centre."}
        case = [c for c in make_cases("xsum", [row, other], 7) if c["input_id"] == 0 and c["fault_type"] == "entity_swap"][0]
        self.assertEqual(case["candidate"], "In March the Glasgow's team won.")
        month_only = {"input_id": 0, "source": "s", "reference": "Work began in March."}
        cases = make_cases("xsum", [month_only, other], 7)
        self.assertEqual([c for c in cases if c["input_id"] == 0 and c["fault_type"] == "entity_swap"], [])

    def test_negation_skipped_for_or_not_and_not_only(self):
        for text in ("They will decide whether or not to go.", "It was not only cold but wet."):
            row = {"input_id": 0, "source": "s", "reference": text}
            cases, skips = make_cases_with_skips("xsum", [row, OTHER], 7)
            self.assertNotIn("negation_flip", {c["fault_type"] for c in cases if c["input_id"] == 0})
            self.assertIn("negation_flip", [s["fault_type"] for s in skips if s["input_id"] == 0])

    def test_surface_keeps_acronym_and_pronoun_case(self):
        for text, expected in (("US forces left.", "US forces left"), ("I left early.", "I left early")):
            row = {"input_id": 0, "source": "s", "reference": text}
            case = by_fault(make_cases("xsum", [row, OTHER], 7), "surface")[0]
            self.assertEqual(case["candidate"], expected)


    def test_entity_swap_rejects_same_referent_synonyms(self):
        row = {"input_id": 0, "source": "s", "reference": "Most American towns changed their rules."}
        other = {"input_id": 1, "source": "x", "reference": "Officials in the United States said it was fine."}
        cases = make_cases("xsum", [row, other], 7)
        self.assertEqual([c for c in cases if c["input_id"] == 0 and c["fault_type"] == "entity_swap"], [])


class OutGuardTests(unittest.TestCase):
    def test_out_outside_runs_p14_is_refused_before_any_work(self):
        import contextlib
        import io
        import semantic_inputs
        saved = semantic_inputs.gpt2_decoder

        def boom():
            raise AssertionError("the tokenizer must not load for a refused --out")
        semantic_inputs.gpt2_decoder = boom
        try:
            for bad in ("runs/p13-x", "runs/p12-cal", "elsewhere/p14-x", "runs/p14-x/../p13-y"):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(build_calibration_set.main(["--seed", "1", "--out", bad]), 2, bad)
                self.assertIn("refusing --out", err.getvalue())
        finally:
            semantic_inputs.gpt2_decoder = saved
        root = build_calibration_set.ROOT
        self.assertEqual(build_calibration_set.resolve_out("runs/p14-calibration-set-v1"),
                         (root / "runs" / "p14-calibration-set-v1").resolve())


if __name__ == "__main__":
    unittest.main()
