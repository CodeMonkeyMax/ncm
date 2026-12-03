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


if __name__ == "__main__":
    unittest.main()
