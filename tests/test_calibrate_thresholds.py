import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import calibrate_thresholds as ct
from calibrate_thresholds import (
    GRID_HIGH, GRID_LOW, MAX_FALSE_PASS, choose_thresholds, second_judge_false_pass, threshold_table,
)
from semantic_protocol import JEV_MODEL, SECOND_MODEL, protocol_hash, request_hash


def case(task, n, kind, fault):
    return {"item_id": f"{task}:{n}:{kind}:{fault}", "task": task, "kind": kind, "fault_type": fault}


def rec(c, tv, me, eq=0.9, **kw):
    r = {"item_id": c["item_id"], "task": c["task"], "p_equivalent": eq, "p_task_valid": tv,
         "p_material_error": me, "error": None, "skip_reason": None,
         "judge_model_resolved": JEV_MODEL, "request_hash": request_hash("jev", c["task"])}
    r.update(kw)
    return r


def row(table, task, high, low):
    return next(r for r in table if r["task"] == task and r["high"] == high and r["low"] == low)


def synthetic(n_wrong=60, wrong=(0.5, 0.5), right=(0.95, 0.05), tasks=("xsum", "wmt14")):
    cases, recs = [], []
    for t in tasks:
        for i in range(n_wrong):
            c = case(t, i, "known_wrong", "number_change")
            cases.append(c)
            recs.append(rec(c, *wrong))
        for i in range(10):
            c = case(t, i, "known_right", "identity")
            cases.append(c)
            recs.append(rec(c, *right))
    return cases, recs


class ChooseTests(unittest.TestCase):
    def test_choose_prefers_least_uncertain_within_false_pass_limit(self):
        cases, recs = [], []
        for t in ("xsum", "wmt14"):
            # wrong case with tv=0.65, me=0.05: passes at high<=0.6 only
            c = case(t, 0, "known_wrong", "negation_flip"); cases.append(c); recs.append(rec(c, 0.65, 0.05))
            for i in range(1, 60):  # clearly failing wrong cases
                c = case(t, i, "known_wrong", "negation_flip"); cases.append(c); recs.append(rec(c, 0.05, 0.95))
            # right cases that are uncertain at high>=0.8, pass at lower highs
            for i in range(10):
                c = case(t, i, "known_right", "identity"); cases.append(c); recs.append(rec(c, 0.75, 0.05))
        table = threshold_table(cases, recs)
        # high=0.6 has 1/60 = 1.67% false pass (<= 2%) -> qualifies; 0.7+ have 0%
        self.assertLessEqual(row(table, "xsum", 0.6, 0.1)["false_pass_rate"], MAX_FALSE_PASS)
        high, low = choose_thresholds(table)
        # At high=0.6 nothing is uncertain for any low; ties go to the lowest low.
        self.assertEqual((high, low), (0.6, 0.1))
        best = min(r["uncertain_share"] for r in table)
        self.assertAlmostEqual(row(table, "xsum", high, low)["uncertain_share"], best)

    def test_gate_exclude_only_drops_the_named_cell(self):
        cases, recs = synthetic()
        for t in ("xsum", "wmt14"):
            for i in range(5):
                c = case(t, 90 + i, "known_wrong", "dropped_clause"); cases.append(c); recs.append(rec(c, 0.99, 0.0))
        table = threshold_table(cases, recs)
        self.assertIsNone(choose_thresholds(table))
        self.assertIsNone(choose_thresholds(table, {("xsum", "dropped_clause")}))  # wmt14 still fails
        both = {("xsum", "dropped_clause"), ("wmt14", "dropped_clause")}
        self.assertEqual(choose_thresholds(table, both), (max(GRID_HIGH), min(GRID_LOW)))
        r = row(table, "xsum", 0.9, 0.1)
        self.assertEqual(ct.gate_false_pass_rate(r), r["false_pass_rate"])
        self.assertEqual(ct.gate_false_pass_rate(r, both), 0.0)

    def test_returns_none_when_no_pair_meets_limit(self):
        cases, recs = [], []
        for t in ("xsum", "wmt14"):
            for i in range(10):
                c = case(t, i, "known_wrong", "entity_swap"); cases.append(c); recs.append(rec(c, 0.99, 0.0))
        self.assertIsNone(choose_thresholds(threshold_table(cases, recs)))

    def test_tie_breaks_by_higher_high_then_lower_low(self):
        cases, recs = synthetic()  # all pairs have identical outcomes: wrong uncertain, right pass
        table = threshold_table(cases, recs)
        self.assertEqual(choose_thresholds(table), (max(GRID_HIGH), min(GRID_LOW)))

    def test_every_task_must_meet_limit(self):
        cases, recs = synthetic(tasks=("xsum",))
        wm = [case("wmt14", i, "known_wrong", "entity_swap") for i in range(10)]
        cases += wm
        recs += [rec(c, 0.99, 0.0) for c in wm]
        self.assertIsNone(choose_thresholds(threshold_table(cases, recs)))

    def test_task_with_no_cases_blocks_qualification(self):
        cases, recs = synthetic(tasks=("xsum",))  # wmt14 absent entirely
        table = threshold_table(cases, recs)
        r = row(table, "wmt14", 0.7, 0.3)
        self.assertEqual((r["n_known_wrong"], r["n_scored"]), (0, 0))
        self.assertIsNone(r["false_pass_rate"])
        self.assertIsNone(choose_thresholds(table))

    def test_task_without_known_wrong_does_not_qualify(self):
        cases, recs = synthetic(tasks=("xsum",))
        c = case("wmt14", 0, "known_right", "identity")
        cases.append(c); recs.append(rec(c, 0.9, 0.05))
        table = threshold_table(cases, recs)
        r = row(table, "wmt14", 0.7, 0.3)
        self.assertIsNone(r["false_pass_rate"])
        self.assertEqual(r["n_known_wrong"], 0)
        self.assertIsNone(choose_thresholds(table))


class TableTests(unittest.TestCase):
    def test_errored_records_excluded_and_counted(self):
        cases, recs = [], []
        for i, (kw, tv, me) in enumerate([
            ({}, 0.9, 0.05),                                  # false pass
            ({}, 0.1, 0.9),                                   # fail
            ({"error": "boom"}, 0.9, 0.05),                   # errored
            ({"skip_reason": "no change"}, None, None),       # skipped
            ({}, 0.5, 0.5),                                   # uncertain
        ]):
            c = case("xsum", i, "known_wrong", "number_change"); cases.append(c); recs.append(rec(c, tv, me, **kw))
        c = case("xsum", 9, "known_right", "identity"); cases.append(c); recs.append(rec(c, 0.9, 0.05, eq=None, error="x"))
        c = case("xsum", 10, "known_wrong", "number_change"); cases.append(c)  # no record at all
        r = row(threshold_table(cases, recs), "xsum", 0.7, 0.3)
        self.assertEqual(r["n_known_wrong"], 3)
        self.assertEqual(r["n_false_pass"], 1)
        self.assertAlmostEqual(r["false_pass_rate"], 1 / 3)
        self.assertEqual(r["n_scored"], 3)
        self.assertAlmostEqual(r["uncertain_share"], 1 / 3)
        self.assertEqual(r["n_errored"], 3)  # error, skip, known_right error
        self.assertEqual(r["n_missing"], 1)
        self.assertEqual(r["n_known_right"], 0)
        self.assertIsNone(r["equivalence_accuracy"])
        self.assertEqual(r["by_fault_type"]["number_change"]["n"], 3)

    def test_equivalence_accuracy_and_per_fault(self):
        cases, recs = [], []
        for i, eq in enumerate((0.9, 0.8, 0.2, 0.5)):
            c = case("xsum", i, "known_right", "surface"); cases.append(c); recs.append(rec(c, 0.9, 0.05, eq=eq))
        for i, f in enumerate(("number_change", "entity_swap")):
            c = case("xsum", 20 + i, "known_wrong", f); cases.append(c); recs.append(rec(c, 0.9 if i else 0.1, 0.05 if i else 0.9))
        r = row(threshold_table(cases, recs), "xsum", 0.7, 0.3)
        self.assertEqual(r["n_known_right"], 4)
        self.assertAlmostEqual(r["equivalence_accuracy"], 0.5)
        self.assertEqual(r["by_fault_type"]["entity_swap"], {"n": 1, "false_pass": 1, "false_pass_rate": 1.0})
        self.assertEqual(r["by_fault_type"]["number_change"]["false_pass"], 0)


class SecondTests(unittest.TestCase):
    def test_second_judge_false_pass(self):
        cases = [case("xsum", i, "known_wrong", "negation_flip") for i in range(4)]
        cases.append(case("xsum", 5, "known_right", "identity"))
        recs = [{"item_id": cases[0]["item_id"], "decision": "pass", "error": None},
                {"item_id": cases[1]["item_id"], "decision": "fail", "error": None},
                {"item_id": cases[2]["item_id"], "decision": None, "error": "refusal"},
                {"item_id": cases[4]["item_id"], "decision": "pass", "error": None}]
        out = second_judge_false_pass(cases, recs)
        self.assertEqual(out["xsum"]["negation_flip"], {"n": 2, "false_pass": 1, "false_pass_rate": 0.5})
        self.assertEqual(out["xsum"]["all"]["n"], 2)
        self.assertEqual(out["xsum"]["all"]["n_errored"], 1)
        self.assertEqual(out["xsum"]["all"]["n_missing"], 1)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def stage(self, wrong=(0.5, 0.5), models=(JEV_MODEL,)):
        cases, recs = synthetic(wrong=wrong)
        for i, r in enumerate(recs):
            r["judge_model_resolved"] = models[i % len(models)]
        write_jsonl(self.root / "runs/p14-calibration-set-v2/cases.jsonl", cases)
        write_jsonl(self.root / "runs/p14-jev-calibration-v1/records.jsonl", recs)
        write_jsonl(self.root / "runs/p14-second-calibration-v1/records.jsonl",
                    [{"item_id": c["item_id"], "decision": "fail", "error": None,
                      "request_hash": request_hash("second", c["task"])} for c in cases])
        return cases

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ct.main(list(args), root=self.root)
        return code, out.getvalue() + err.getvalue()

    @property
    def protocol(self):
        return self.root / "configs/phase1/semantic-protocol.json"

    def test_freeze_writes_protocol_and_refuses_overwrite(self):
        self.stage()
        code, _ = self.run_cli()
        self.assertEqual(code, 0)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertEqual((p["high"], p["low"]), (0.9, 0.1))
        self.assertEqual(p["protocol_hash"], protocol_hash(0.9, 0.1))
        self.assertEqual(p["request_hash"]["jev"]["xsum"], request_hash("jev", "xsum"))
        self.assertEqual(p["request_hash"]["second"]["wmt14"], request_hash("second", "wmt14"))
        self.assertEqual(p["jev_model_resolved"], [JEV_MODEL])
        self.assertEqual(p["second_model"], SECOND_MODEL)
        self.assertEqual(p["calibration_seed"], 20261202)
        cases_path = self.root / "runs/p14-calibration-set-v2/cases.jsonl"
        self.assertEqual(p["calibration_set_sha256"], hashlib.sha256(cases_path.read_bytes()).hexdigest())
        self.assertIn("frozen_utc", p)
        self.assertEqual(p["counts"]["xsum"]["n_known_wrong"], 60)
        self.assertNotIn("source", self.protocol.read_text(encoding="utf-8"))
        self.assertTrue((self.root / "runs/p14-calibration-v1/calibration.json").exists())
        before = self.protocol.read_text(encoding="utf-8")
        code, msg = self.run_cli()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.protocol.read_text(encoding="utf-8"), before)
        code, _ = self.run_cli("--new-version")
        self.assertEqual(code, 0)
        self.assertTrue((self.root / "configs/phase1/semantic-protocol-v2.json").exists())
        self.assertEqual(self.protocol.read_text(encoding="utf-8"), before)

    def test_no_qualifying_pair_writes_calibration_only(self):
        self.stage(wrong=(0.99, 0.0))
        code, msg = self.run_cli()
        self.assertNotEqual(code, 0)
        self.assertIn("no (high, low) pair", msg)
        self.assertFalse(self.protocol.exists())
        cal = json.loads((self.root / "runs/p14-calibration-v1/calibration.json").read_text(encoding="utf-8"))
        self.assertIsNone(cal["chosen"])

    def test_refused_freeze_writes_nothing(self):
        self.stage()
        self.assertEqual(self.run_cli()[0], 0)
        cal = self.root / "runs/p14-calibration-v1/calibration.json"
        before = cal.read_text(encoding="utf-8")
        cal.write_text(before + " ", encoding="utf-8")  # sentinel: must survive a refused rerun
        marked = cal.read_text(encoding="utf-8")
        self.assertEqual(self.run_cli()[0], 3)
        self.assertEqual(cal.read_text(encoding="utf-8"), marked)

    def test_models_only_from_scored_case_records(self):
        cases = self.stage()
        path = self.root / "runs/p14-jev-calibration-v1/records.jsonl"
        extra = [rec(cases[0], 0.5, 0.5, judge_model_resolved="jev-stray") | {"item_id": "not-a-case"},
                 rec(cases[1], 0.5, 0.5, judge_model_resolved="jev-err", error="boom"),
                 rec(cases[2], None, None, judge_model_resolved="jev-skip", skip_reason="x")]
        with path.open("a", encoding="utf-8") as f:
            for r in extra:
                f.write(json.dumps(r) + "\n")
        # The errored and skipped records now make calibration incomplete (F4).
        self.assertEqual(self.run_cli()[0], ct.EXIT_INCOMPLETE)
        self.assertEqual(self.run_cli("--allow-incomplete")[0], 0)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertEqual(p["jev_model_resolved"], [JEV_MODEL])
        self.assertTrue(p["incomplete_calibration"])

    def test_seed_fallback_warns(self):
        self.stage()
        _, msg = self.run_cli()
        self.assertIn("using default 20261202", msg)
        (self.root / "runs/p14-calibration-set-v2/manifest.json").write_text('{"seed": 7}')
        self.protocol.unlink()
        _, msg = self.run_cli()
        self.assertNotIn("using default", msg)
        self.assertEqual(json.loads(self.protocol.read_text(encoding="utf-8"))["calibration_seed"], 7)

    def test_missing_input_fails_clearly(self):
        self.stage()
        (self.root / "runs/p14-second-calibration-v1/records.jsonl").unlink()
        code, msg = self.run_cli()
        self.assertNotEqual(code, 0)
        self.assertIn("records.jsonl", msg)
        self.assertFalse(self.protocol.exists())

    def test_rejects_out_dir_outside_p14(self):
        self.stage()
        code, msg = self.run_cli("--out", "runs/p13-x")
        self.assertNotEqual(code, 0)
        self.assertFalse((self.root / "runs/p13-x").exists())

    def test_other_resolved_model_refuses_freeze(self):
        for models in ((JEV_MODEL, "jev-1.15.0"), ("jev-1.15.0",)):
            self.stage(models=models)
            code, msg = self.run_cli()
            self.assertEqual(code, ct.EXIT_WRONG_MODEL, msg)
            self.assertIn("jev-1.15.0", msg)
            self.assertFalse(self.protocol.exists())
            cal = json.loads((self.root / "runs/p14-calibration-v1/calibration.json").read_text(encoding="utf-8"))
            self.assertIn("jev-1.15.0", cal["jev_model_resolved"])
            # --allow-incomplete does not bypass the model check
            self.assertEqual(self.run_cli("--allow-incomplete")[0], ct.EXIT_WRONG_MODEL)

    def load_jsonl(self, rel):
        path = self.root / rel
        return path, [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_missing_jev_record_refuses_freeze_but_writes_evidence(self):
        self.stage()
        path, recs = self.load_jsonl("runs/p14-jev-calibration-v1/records.jsonl")
        write_jsonl(path, recs[1:])
        code, msg = self.run_cli()
        self.assertEqual(code, ct.EXIT_INCOMPLETE)
        self.assertIn("incomplete", msg)
        self.assertFalse(self.protocol.exists())
        cal = json.loads((self.root / "runs/p14-calibration-v1/calibration.json").read_text(encoding="utf-8"))
        self.assertTrue(cal["incomplete_calibration"])
        self.assertEqual(cal["completeness"]["xsum"]["jev_n_missing"], 1)

    def test_errored_jev_or_missing_second_record_refuses_freeze(self):
        self.stage()
        path, recs = self.load_jsonl("runs/p14-jev-calibration-v1/records.jsonl")
        recs[-1].update(error="boom", p_task_valid=None, p_material_error=None)
        write_jsonl(path, recs)
        self.assertEqual(self.run_cli()[0], ct.EXIT_INCOMPLETE)
        self.stage()
        path, recs = self.load_jsonl("runs/p14-second-calibration-v1/records.jsonl")
        write_jsonl(path, recs[:-2])
        code, msg = self.run_cli()
        self.assertEqual(code, ct.EXIT_INCOMPLETE)
        cal = json.loads((self.root / "runs/p14-calibration-v1/calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(cal["completeness"]["wmt14"]["second_n_missing"], 2)

    def test_allow_incomplete_records_flag_and_counts(self):
        self.stage()
        path, recs = self.load_jsonl("runs/p14-jev-calibration-v1/records.jsonl")
        write_jsonl(path, recs[1:])
        self.assertEqual(self.run_cli("--allow-incomplete")[0], 0)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertTrue(p["incomplete_calibration"])
        self.assertEqual(p["incomplete_counts"]["xsum"]["jev_n_missing"], 1)

    def test_complete_calibration_records_flag_false(self):
        self.stage()
        self.assertEqual(self.run_cli()[0], 0)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertFalse(p["incomplete_calibration"])
        self.assertNotIn("incomplete_counts", p)
        self.assertEqual(p["gate_exclude"], [])

    def test_stale_request_hash_refuses_and_writes_nothing(self):
        for rel in ("runs/p14-jev-calibration-v1/records.jsonl",
                    "runs/p14-second-calibration-v1/records.jsonl"):
            self.stage()
            path, recs = self.load_jsonl(rel)
            recs[0]["request_hash"] = "0" * 64
            del recs[1]["request_hash"]
            write_jsonl(path, recs)
            cal = self.root / "runs/p14-calibration-v1/calibration.json"
            if cal.exists():
                cal.unlink()
            code, msg = self.run_cli()
            self.assertEqual(code, ct.EXIT_STALE_REQUEST, rel)
            self.assertIn("2 of 140", msg)
            self.assertFalse(cal.exists())
            self.assertFalse(self.protocol.exists())

    def gate_fixture(self):
        """xsum dropped_clause passes too often at every pair; everything else is clean."""
        cases, recs = synthetic()
        for i in range(5):
            c = case("xsum", 100 + i, "known_wrong", "dropped_clause")
            cases.append(c)
            recs.append(rec(c, 0.99, 0.0))
        write_jsonl(self.root / "runs/p14-calibration-set-v2/cases.jsonl", cases)
        write_jsonl(self.root / "runs/p14-jev-calibration-v1/records.jsonl", recs)
        write_jsonl(self.root / "runs/p14-second-calibration-v1/records.jsonl",
                    [{"item_id": c["item_id"], "decision": "fail", "error": None,
                      "request_hash": request_hash("second", c["task"])} for c in cases])

    def test_gate_exclude_leaves_cell_out_of_gate_but_reports_it(self):
        self.gate_fixture()
        code, _ = self.run_cli()
        self.assertEqual(code, ct.EXIT_NO_PAIR)  # default: no exclusion, gate fails
        code, msg = self.run_cli("--gate-exclude", "xsum:dropped_clause")
        self.assertEqual(code, 0, msg)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertEqual(p["gate_exclude"], ["xsum:dropped_clause"])
        cal = json.loads((self.root / "runs/p14-calibration-v1/calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(cal["gate_exclude"], ["xsum:dropped_clause"])
        r = row(cal["table"], "xsum", p["high"], p["low"])
        self.assertEqual(r["by_fault_type"]["dropped_clause"]["false_pass"], 5)  # still reported
        self.assertGreater(r["false_pass_rate"], MAX_FALSE_PASS)
        self.assertEqual(r["gate_false_pass_rate"], 0.0)

    def test_override_freezes_owner_pair_and_records_rule_choice(self):
        self.stage()
        code, msg = self.run_cli("--override", "0.8,0.2", "--override-reason", "owner: stricter")
        self.assertEqual(code, 0, msg)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertEqual((p["high"], p["low"]), (0.8, 0.2))
        self.assertEqual(p["protocol_hash"], protocol_hash(0.8, 0.2))
        self.assertEqual(p["chosen_by"], "owner_override")
        self.assertEqual(p["rule_choice"], [0.9, 0.1])
        self.assertEqual(p["override_reason"], "owner: stricter")
        self.assertEqual(p["counts"]["xsum"]["n_known_wrong"], 60)
        cal = json.loads((self.root / "runs/p14-calibration-v1/calibration.json").read_text(encoding="utf-8"))
        self.assertEqual((cal["chosen"], cal["rule_choice"]), ([0.8, 0.2], [0.9, 0.1]))

    def test_rule_choice_is_recorded_without_override(self):
        self.stage()
        self.assertEqual(self.run_cli()[0], 0)
        p = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertEqual((p["chosen_by"], p["rule_choice"]), ("rule", [0.9, 0.1]))
        self.assertNotIn("override_reason", p)

    def test_override_must_be_on_grid_and_have_a_reason(self):
        self.stage()
        for args in (("--override", "0.75,0.2", "--override-reason", "x"),
                     ("--override", "0.8", "--override-reason", "x"),
                     ("--override", "0.2,0.8", "--override-reason", "x"),
                     ("--override", "0.8,0.2"),
                     ("--override-reason", "x")):
            code, _ = self.run_cli(*args)
            self.assertEqual(code, ct.EXIT_USAGE, args)
        self.assertFalse(self.protocol.exists())

    def test_override_must_meet_the_gate(self):
        self.gate_fixture()  # xsum dropped_clause passes everywhere unless excluded
        code, msg = self.run_cli("--override", "0.8,0.2", "--override-reason", "x")
        self.assertEqual(code, ct.EXIT_OVERRIDE_FAILS_GATE, msg)
        self.assertFalse(self.protocol.exists())
        code, msg = self.run_cli("--override", "0.8,0.2", "--override-reason", "x",
                                 "--gate-exclude", "xsum:dropped_clause")
        self.assertEqual(code, 0, msg)

    def test_gate_exclude_rejects_unknown_cells(self):
        self.stage()
        for bad in ("xsum", "sudoku:dropped_clause", "xsum:typo", "xsum:identity"):
            code, msg = self.run_cli("--gate-exclude", bad)
            self.assertEqual(code, ct.EXIT_USAGE, bad)
        self.assertFalse(self.protocol.exists())


if __name__ == "__main__":
    unittest.main()
