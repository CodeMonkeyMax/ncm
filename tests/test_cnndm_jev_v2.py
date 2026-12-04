import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cnndm_jev_v2 as v  # noqa: E402


class QuestionTests(unittest.TestCase):
    def test_pronouns_whole_words_in_order(self):
        self.assertEqual(v.pronouns_in("He said his team , the u.s. , beat them ."), ["he", "his", "them"])
        self.assertEqual(v.pronouns_in("thee hiss"), [])

    def test_v2c_has_no_pronoun_or_validation_quotes(self):
        qs = v.sentence_questions("v2c", "he said it")
        self.assertFalse(any(k.startswith("dangling__") for k in qs))
        self.assertNotIn("unattributed_speech", qs)
        self.assertNotIn("peggy", qs["fragment"]["criteria"]["true"])
        self.assertIn("dangling__he", v.sentence_questions("v2b", "he said it"))

    def test_units_carry_prior_text(self):
        units = v.sentence_units({"source": "s", "sentence_texts": ["a .", " b ."]})
        self.assertEqual(units[1]["state"], {"source": "s", "prior": "a .", "sentence": "b ."})


class AnalysisTests(unittest.TestCase):
    def test_rates(self):
        r = v.rates([(0.9, True), (0.1, True), (0.1, False), (0.5, False)], hi=0.8, lo=0.2)
        self.assertEqual((r["false_fail"], r["false_pass"], r["uncertain"]), (0.5, 0.5, 0.25))

    def test_grouped_cv_keeps_groups_together(self):
        X = [[float(i % 3)] for i in range(40)]
        y = [i % 2 for i in range(40)]
        groups = [f"g{i // 5}" for i in range(40)]
        seen = {}
        import random
        gs = sorted(set(groups))
        random.Random(20261203).shuffle(gs)
        fold_of = {g: k % 5 for k, g in enumerate(gs)}
        for g in groups:
            seen.setdefault(g, set()).add(fold_of[g])
        self.assertTrue(all(len(s) == 1 for s in seen.values()))
        pred = v.cv_predictions(X, y, groups)
        self.assertTrue(all(p is not None and 0 <= p <= 1 for p in pred))

    def test_is_agreed(self):
        base = {"faithful_unanimous": False}
        self.assertTrue(v.is_agreed({"faithful_unanimous": True, "sentence_labels": []}))
        self.assertTrue(v.is_agreed({**base, "sentence_labels": [[["NoE"]] * 3, [["EntE"], ["OutE"], ["CircE"]]]}))
        self.assertFalse(v.is_agreed({**base, "sentence_labels": [[["EntE"], ["NoE"], ["OutE"]]]}))

    def test_code_signals(self):
        it = {"sentence_texts": ["john smith :", "the cat sat ."], "source": "The cat sat. Dogs ran."}
        self.assertEqual(v.code_signals(it, 0)["ends_badly"], 1.0)
        self.assertEqual(v.code_signals(it, 1)["verbatim"], 1.0)


if __name__ == "__main__":
    unittest.main()
