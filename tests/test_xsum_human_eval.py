import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import xsum_human_eval as x  # noqa: E402


def row(bbcid, system, worker, kind, summary="a summary"):
    return {"bbcid": bbcid, "system": system, "worker_id": worker,
            "hallucination_type": kind, "summary": summary}


class Labels(unittest.TestCase):
    def test_unescape(self):
        self.assertEqual(x.unescape("bahrain\\'s"), "bahrain's")

    def test_worker_clean_only_if_every_row_null(self):
        rows = [row("1", "Gold", "w0", "NULL"), row("1", "Gold", "w1", "NULL"),
                row("1", "Gold", "w2", "extrinsic"), row("1", "Gold", "w2", "intrinsic")]
        lab = x.human_labels(rows)[("1", "Gold")]
        self.assertEqual((lab["workers"], lab["clean_workers"]), (3, 2))
        self.assertTrue(lab["faithful_majority"])
        self.assertFalse(lab["faithful_unanimous"])

    def test_two_workers_need_both_clean_for_majority(self):
        rows = [row("2", "PtGen", "w0", "NULL"), row("2", "PtGen", "w1", "extrinsic")]
        self.assertFalse(x.human_labels(rows)[("2", "PtGen")]["faithful_majority"])

    def test_held_out_positions_excluded(self):
        rows = [row("a", "Gold", "w0", "NULL"), row("b", "Gold", "w0", "NULL")]
        pmap = {"a": {"positions": [150]}, "b": {"positions": [300]}}
        passages = {300: list(range(600))}
        items, report = x.build_items(rows, pmap, passages, {300: "ref"}, lambda t: "src")
        self.assertEqual([i["bbcid"] for i in items], ["b"])
        self.assertEqual(report["excluded_bbcids_in_inputs_0_199"], ["a"])


class PrefixCheck(unittest.TestCase):
    def decode(self, tokens):
        return "".join(self.vocab[t] for t in tokens if t in self.vocab)

    def setUp(self):
        self.vocab = {1: "Art ", 2: "icle. ", 3: "The reference sentence here.", x.PAD: ""}

    def test_clean_and_leaking(self):
        article = [1, 2] * 256  # 512 tokens
        ok = article + [3]
        leaky = [3] + article[1:] + [3]
        items = [{"test_position": 0}, {"test_position": 1}]
        refs = {0: "The reference sentence here.", 1: "The reference sentence here."}
        bad = x.check_prefix_clean(items, {0: ok, 1: leaky}, refs, self.decode)
        self.assertEqual(bad, [1])

    def test_padded_short_article(self):
        passage = [1, 2] + [x.PAD] * 510 + [3]
        bad = x.check_prefix_clean([{"test_position": 0}], {0: passage},
                                   {0: "The reference sentence here."}, self.decode)
        self.assertEqual(bad, [])


class Analysis(unittest.TestCase):
    def test_three_way(self):
        self.assertEqual([x.three_way(p, 0.8, 0.2) for p in (0.1, 0.2, 0.5, 0.8, None)],
                         ["clean", "clean", "uncertain", "error", "missing"])

    def test_confusion_rates(self):
        items = [{"f": True}, {"f": True}, {"f": False}, {"f": False}]
        dec = iter(["clean", "error", "clean", "uncertain"])
        decisions = {id(i): next(dec) for i in items}
        c = x.confusion(items, lambda i: decisions[id(i)], "f")
        self.assertEqual(c["false_fail_rate"], 0.5)
        self.assertEqual(c["false_pass_rate"], 0.5)
        self.assertEqual(c["n_confident"], 3)

    def test_kappa_and_auc(self):
        self.assertAlmostEqual(x.cohen_kappa([(True, True), (False, False)]), 1.0)
        self.assertEqual(x.auc([0.9, 0.8], [0.1]), 1.0)
        self.assertEqual(x.auc([0.5], [0.5]), 0.5)

    def test_sample_balanced_and_deterministic(self):
        items = [{"item_id": f"{s}{k}{f}", "system": s, "faithful_majority": f}
                 for s in x.SYSTEMS for f in (True, False) for k in range(40)]
        a = x.stratified_sample(items, per_label=20)
        b = x.stratified_sample(items, per_label=20)
        self.assertEqual([i["item_id"] for i in a], [i["item_id"] for i in b])
        self.assertEqual(len(a), 40)
        self.assertEqual(sum(i["system"] == "Gold" and i["faithful_majority"] for i in a), 4)


if __name__ == "__main__":
    unittest.main()
