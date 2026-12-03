"""Stage 4 ("full"): inputs 0-199 of one or both tasks, through the same scripts as the pilot."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_semantic
import audit_sample
import judge_jev
import judge_second
from analyze_semantic import analyze

HIGH, LOW = 0.8, 0.2


def _jev(item_id, task, p_valid, p_error):
    return {"item_id": item_id, "task": task, "p_task_valid": p_valid, "p_material_error": p_error,
            "p_equivalent": 0.5, "error": None, "skip_reason": None}


class StageIdsTest(unittest.TestCase):
    def test_full_stage_is_the_200_held_out_inputs_and_contains_the_pilot(self):
        self.assertEqual(list(judge_jev.STAGE_INPUT_IDS["full"]), list(range(200)))
        self.assertEqual(list(judge_jev.STAGE_INPUT_IDS["pilot"]), list(range(25)))
        self.assertTrue(set(judge_jev.PILOT_INPUT_IDS) <= set(judge_jev.STAGE_INPUT_IDS["full"]))

    def test_unknown_stage_is_refused(self):
        with self.assertRaises(ValueError):
            judge_jev.load_items("everything", ["wmt14"])


class CliTest(unittest.TestCase):
    def test_jev_accepts_full(self):
        args = judge_jev._parse(["--items", "full", "--task", "wmt14", "--out", "runs/p14-x",
                                 "--cap-usd", "1"])
        self.assertEqual(args.items, "full")

    def test_jev_still_refuses_unknown_items(self):
        with self.assertRaises(SystemExit):
            judge_jev._parse(["--items", "test", "--task", "wmt14", "--out", "runs/p14-x",
                              "--cap-usd", "1"])

    def test_second_defaults_keep_the_pilot_behaviour(self):
        args = judge_second._parse(["--group", "uncertain", "--out", "runs/p14-x", "--cap-usd", "1"])
        self.assertEqual((args.stage, args.task), ("pilot", "both"))
        self.assertEqual(Path(args.audit_sample), judge_second.AUDIT_SAMPLE)

    def test_second_accepts_full_one_task_and_a_sample_path(self):
        args = judge_second._parse(["--group", "audit", "--out", "runs/p14-x", "--cap-usd", "1",
                                    "--stage", "full", "--task", "wmt14",
                                    "--audit-sample", "runs/p14-audit-full-v1/sample.jsonl"])
        self.assertEqual((args.stage, args.task), ("full", "wmt14"))
        self.assertTrue(args.audit_sample.endswith("sample.jsonl"))

    def test_audit_and_analysis_default_to_pilot_both(self):
        a = audit_sample._parse([])
        b = analyze_semantic._parse([])
        self.assertEqual((a.stage, a.task, b.stage, b.task), ("pilot", "both", "pilot", "both"))


class OneTaskAnalysisTest(unittest.TestCase):
    def test_validate_pools_checks_only_the_chosen_task(self):
        pools = {"wmt14": {i: [f"wmt14:test:{i}:candidate:{r}" for r in range(4)] for i in range(3)}}
        analyze_semantic.validate_pools(pools, input_ids=(0, 1, 2), candidates=4, tasks=("wmt14",))
        with self.assertRaises(analyze_semantic.AnalysisInputError):  # both tasks still expected
            analyze_semantic.validate_pools(pools, input_ids=(0, 1, 2), candidates=4)

    def test_analyze_records_the_stage_inputs_and_only_present_tasks(self):
        ids = (0, 1, 2)
        pools = {"wmt14": {i: [f"wmt14:test:{i}:candidate:{r}" for r in range(4)] for i in ids}}
        recs = [_jev(c, "wmt14", 0.95, 0.05) for ids_ in pools["wmt14"].values() for c in ids_]
        lexical = {r["item_id"]: 50.0 for r in recs}
        out = analyze(pools=pools, jev_records=recs, second_uncertain=[], second_audit=None,
                      lexical=lexical, high=HIGH, low=LOW, bootstrap_samples=50, ks=(1, 4),
                      input_ids=ids)
        self.assertEqual(out["pilot"]["input_ids"], [0, 1, 2])
        self.assertEqual(list(out["tasks"]), ["wmt14"])
        self.assertEqual(out["tasks"]["wmt14"]["curves"]["4"]["jev_scored"]["mean"], 1.0)


class BeforeFirstPassTest(unittest.TestCase):
    def _rec(self, input_id, rank, p):
        return dict(_jev(f"wmt14:test:{input_id}:candidate:{rank}", "wmt14", *p),
                    input_id=input_id, candidate_rank=rank)

    def test_keeps_only_items_ranked_before_the_first_pass(self):
        P, U, F = (0.95, 0.05), (0.5, 0.5), (0.05, 0.95)
        recs = [self._rec(0, 0, U), self._rec(0, 1, F), self._rec(0, 2, P), self._rec(0, 3, U),
                self._rec(1, 0, U), self._rec(1, 5, U)]  # input 1 has no pass: keep all
        items = [{"item_id": r["item_id"], "task": "wmt14", "input_id": r["input_id"],
                  "candidate_rank": r["candidate_rank"]} for r in recs if r["p_task_valid"] == 0.5]
        kept = judge_second.before_first_pass(items, recs, HIGH, LOW)
        self.assertEqual([i["item_id"] for i in kept],
                         ["wmt14:test:0:candidate:0", "wmt14:test:1:candidate:0",
                          "wmt14:test:1:candidate:5"])

    def test_pruning_leaves_judge_resolved_curves_unchanged(self):
        from analyze_semantic import curves
        P, U, F = (0.95, 0.05), (0.5, 0.5), (0.05, 0.95)
        layout = {0: [U, F, P, U], 1: [U, U, F, F], 2: [F, U, P, U]}
        recs = [self._rec(i, r, p) for i, ps in layout.items() for r, p in enumerate(ps)]
        pools = {i: [f"wmt14:test:{i}:candidate:{r}" for r in range(4)] for i in layout}
        unc = [r for r in recs if r["p_task_valid"] == 0.5]
        second_all = {r["item_id"]: {"item_id": r["item_id"], "task": "wmt14", "decision": "pass",
                                     "error": None} for r in unc}
        items = [{"item_id": r["item_id"], "task": "wmt14", "input_id": r["input_id"],
                  "candidate_rank": r["candidate_rank"]} for r in unc]
        kept = {i["item_id"] for i in judge_second.before_first_pass(items, recs, HIGH, LOW)}
        second_kept = {k: v for k, v in second_all.items() if k in kept}
        jev = {r["item_id"]: r for r in recs}
        lex = {r["item_id"]: 1.0 for r in recs}
        a = curves("wmt14", pools, jev, second_all, lex, HIGH, LOW, (1, 2, 4), 50, 1)
        b = curves("wmt14", pools, jev, second_kept, lex, HIGH, LOW, (1, 2, 4), 50, 1)
        for k in ("1", "2", "4"):
            self.assertEqual(a[k]["judge_resolved"], b[k]["judge_resolved"])
        self.assertLess(len(second_kept), len(second_all))


if __name__ == "__main__":
    unittest.main()
