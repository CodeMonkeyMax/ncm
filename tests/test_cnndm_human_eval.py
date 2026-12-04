import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cnndm_human_eval as c  # noqa: E402


def sent(*labels):
    return {f"annotator_{k}": l for k, l in enumerate(labels)}


class LabelTests(unittest.TestCase):
    def test_sentence_error_needs_majority(self):
        self.assertFalse(c.sentence_has_error(sent(["NoE"], ["NoE"], ["EntE"])))
        self.assertTrue(c.sentence_has_error(sent(["RelE"], ["NoE"], ["EntE", "CircE"])))
        self.assertTrue(c.sentence_has_error(sent(["OtherE"], ["GramE"], ["NoE"])))

    def test_summary_label(self):
        clean = sent(["NoE"], ["NoE"], ["NoE"])
        minority = sent(["NoE"], ["NoE"], ["EntE"])
        bad = sent(["EntE"], ["EntE"], ["NoE"])
        lab = c.summary_label([clean, minority])
        self.assertTrue(lab["faithful_majority"])
        self.assertFalse(lab["faithful_unanimous"])
        lab = c.summary_label([clean, bad])
        self.assertFalse(lab["faithful_majority"])
        self.assertEqual(lab["error_sentences"], 1)
        self.assertTrue(c.summary_label([clean])["faithful_unanimous"])


def make(hash_, system, faithful, factuality=None):
    sents = [sent(["NoE"], ["NoE"], ["NoE"])] if faithful else [sent(["EntE"], ["EntE"], ["NoE"])]
    bench = {"hash": hash_, "model_name": system, "article": f"article {hash_}", "reference": f"ref {hash_}",
             "summary": f"{system} summary", "split": "test"}
    human = {"hash": hash_, "model_name": system, "dataset": "cnndm", "split": "test",
             "Factuality": (1.0 if faithful else 0.5) if factuality is None else factuality}
    sentence_row = dict(bench, summary_sentences_annotations=sents)
    return bench, human, sentence_row


class BuildTests(unittest.TestCase):
    def test_build_keeps_cnndm_and_reports_mismatch(self):
        rows = [make("a", "bart", True), make("a", "pgn", False, factuality=1.0), make("b", "bus", True)]
        bbc = ({"hash": "x", "model_name": "BERTS2S"}, {"hash": "x", "model_name": "BERTS2S", "dataset": "bbc",
                                                         "Factuality": 1.0}, None)
        bench = [r[0] for r in rows] + [bbc[0]]
        human = [r[1] for r in rows] + [bbc[1]]
        items, report = c.build_items(bench, human, [r[2] for r in rows])
        self.assertEqual(len(items), 3)
        self.assertEqual(report["articles"], 2)
        self.assertEqual(report["factuality_vs_majority_mismatches"], 1)
        self.assertTrue(all(i["task"] == "xsum" for i in items))  # frozen summarization wording
        self.assertEqual(items[0]["source"], "article a")

    def test_variants(self):
        items, _ = c.build_items(*map(list, zip(*[make("a", "bart", True), make("a", "pgn", False)])))
        blank = c.variant_items(items, "blank-ref")
        self.assertTrue(all(i["reference"] == "" and i["item_id"].endswith(":blankref") for i in blank))
        gold = c.variant_items(items, "gold")
        self.assertEqual(len(gold), 1)
        self.assertEqual(gold[0]["candidate"], "ref a")
        self.assertEqual(gold[0]["reference"], "")
        pre = c.variant_items(items, "prefix512", decode=lambda ids: " ".join(ids),
                              encode=lambda s: ["w"] * 600)
        self.assertTrue(pre[0]["source_truncated"])
        self.assertEqual(len(pre[0]["source"].split()), c.PREFIX_LEN)
        self.assertEqual(items[0]["reference"], "ref a")  # originals untouched


class SampleAndDecisionTests(unittest.TestCase):
    def test_stratified_sample_caps_cells_and_is_deterministic(self):
        items = [{"item_id": f"{s}:{k}", "system": s, "faithful_majority": k % 2 == 0}
                 for s in c.SYSTEMS for k in range(60)]
        a, b = c.stratified_sample(items), c.stratified_sample(items)
        self.assertEqual([i["item_id"] for i in a], [i["item_id"] for i in b])
        self.assertEqual(len(a), len(c.SYSTEMS) * 2 * c.SAMPLE_PER_CELL)
        small = [i for i in items if i["system"] != "s2s" or i["faithful_majority"] is False][:]
        small += [{"item_id": "s2s:only", "system": "s2s", "faithful_majority": True}]
        got = c.stratified_sample(small)
        self.assertEqual(sum(1 for i in got if i["system"] == "s2s" and i["faithful_majority"]), 1)

    def test_decision_rule(self):
        self.assertTrue(c.decision({"false_pass_rate": 0.02, "false_fail_rate": 0.2})["cnndm_may_enter_semantic_scoring"])
        self.assertFalse(c.decision({"false_pass_rate": 0.021, "false_fail_rate": 0.1})["cnndm_may_enter_semantic_scoring"])
        self.assertFalse(c.decision({"false_pass_rate": 0.0, "false_fail_rate": 0.25})["cnndm_may_enter_semantic_scoring"])
        self.assertFalse(c.decision({"false_pass_rate": None, "false_fail_rate": 0.0})["cnndm_may_enter_semantic_scoring"])

    def test_spearman(self):
        self.assertAlmostEqual(c._spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(c._spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


if __name__ == "__main__":
    unittest.main()
