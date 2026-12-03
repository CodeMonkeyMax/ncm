import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_semantic
from analyze_phase1 import analyze_candidate_pool, bootstrap_mean_interval
from analyze_semantic import (
    analyze, build_pools, curves, jev_status, judge_resolved_decisions, lexical_from_run,
    main, pass_within_k, reference_equivalent_decisions, review_outcomes, spend_summary,
    threshold_sensitivity,
)

HIGH, LOW = 0.8, 0.2
PASS, FAIL, UNC = (0.95, 0.05), (0.05, 0.95), (0.5, 0.5)


def item_id(task, i, r):
    return f"{task}:test:{i}:candidate:{r}"


def items_for(task, inputs=2, ranks=4):
    return [{"item_id": item_id(task, i, r), "task": task, "input_id": i, "candidate_rank": r}
            for i in range(inputs) for r in reversed(range(ranks))]  # unsorted on purpose


def jrec(task, i, r, kind, p_equivalent=None, **extra):
    probs = {"pass": PASS, "fail": FAIL, "unc": UNC}.get(kind, (None, None))
    rec = {"item_id": item_id(task, i, r), "task": task, "input_id": i, "candidate_rank": r,
           "p_task_valid": probs[0], "p_material_error": probs[1], "p_equivalent": p_equivalent,
           "error": None, "skip_reason": None, "reused_from": None}
    if kind == "error":
        rec["error"] = "boom"
    if kind == "skip":
        rec["skip_reason"] = "generation_error"
    rec.update(extra)
    return rec


def srec(task, i, r, decision, error=None):
    return {"item_id": item_id(task, i, r), "decision": decision, "error": error,
            "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001, "batch_id": "b"}


def by_id(records):
    return {r["item_id"]: r for r in records}


class PassWithinKTests(unittest.TestCase):
    def test_pass_within_k_is_monotone_and_prefix_based(self):
        decisions = {0: ["fail", "pass", "fail", "fail"], 1: ["fail", "fail", "fail", "pass"],
                     2: ["pass", "fail", "fail", "fail"], 3: ["fail"] * 4}
        previous = {i: 0.0 for i in decisions}
        for k in (1, 2, 3, 4):
            got = pass_within_k(decisions, k)
            self.assertTrue(all(got[i] >= previous[i] for i in got))
            previous = got
        self.assertEqual(pass_within_k(decisions, 1), {0: 0.0, 1: 0.0, 2: 1.0, 3: 0.0})
        self.assertEqual(pass_within_k(decisions, 2), {0: 1.0, 1: 0.0, 2: 1.0, 3: 0.0})
        self.assertEqual(pass_within_k(decisions, 4), {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.0})

    def test_short_pool_raises_instead_of_shrinking_k(self):
        with self.assertRaises(ValueError):
            pass_within_k({0: ["pass", "pass"]}, 4)

    def test_pools_follow_candidate_rank_not_input_order(self):
        pools = build_pools(items_for("xsum"))
        self.assertEqual(pools["xsum"][0], [item_id("xsum", 0, r) for r in range(4)])
        records = by_id([jrec("xsum", 0, 0, "fail"), jrec("xsum", 0, 3, "pass")])
        got = curves("xsum", {0: pools["xsum"][0]}, records, {}, {}, HIGH, LOW, ks=(1, 4),
                     bootstrap_samples=20)
        self.assertEqual(got["1"]["jev_scored"]["mean"], 0.0)
        self.assertEqual(got["4"]["jev_scored"]["mean"], 1.0)


class DecisionTests(unittest.TestCase):
    def test_uncertain_never_counts_as_pass(self):
        pools = build_pools(items_for("xsum", inputs=2))["xsum"]
        records = by_id([jrec("xsum", 0, r, "unc") for r in range(4)]
                        + [jrec("xsum", 1, 0, "pass")]
                        + [jrec("xsum", 1, r, "fail") for r in range(1, 4)])
        got = curves("xsum", pools, records, {}, {}, HIGH, LOW, ks=(1, 4), bootstrap_samples=20)
        self.assertEqual(got["4"]["jev_scored"]["mean"], 0.5)
        self.assertEqual(got["4"]["share_pools_with_uncertain"], 0.5)
        self.assertEqual(got["1"]["share_pools_with_uncertain"], 0.5)

    def test_judge_resolved_uses_second_only_where_jev_uncertain(self):
        ids = [item_id("xsum", 0, r) for r in range(5)]
        records = by_id([
            jrec("xsum", 0, 0, "fail"),   # confident fail, second says pass -> stays fail
            jrec("xsum", 0, 1, "pass"),   # confident pass, second says fail -> stays pass
            jrec("xsum", 0, 2, "unc"),    # uncertain, second pass -> pass
            jrec("xsum", 0, 3, "error"),  # errored, second fail -> fail
            jrec("xsum", 0, 4, "unc"),    # uncertain, second uncertain -> not pass
        ])
        second = by_id([srec("xsum", 0, 0, "pass"), srec("xsum", 0, 1, "fail"),
                        srec("xsum", 0, 2, "pass"), srec("xsum", 0, 3, "fail"),
                        srec("xsum", 0, 4, "uncertain")])
        got = judge_resolved_decisions(ids, records, second, HIGH, LOW)
        self.assertEqual(got, ["fail", "pass", "pass", "fail", "uncertain"])

    def test_second_error_or_missing_does_not_resolve(self):
        ids = [item_id("xsum", 0, r) for r in range(3)]
        records = by_id([jrec("xsum", 0, 0, "unc"), jrec("xsum", 0, 1, "unc"),
                         jrec("xsum", 0, 2, "error")])
        second = by_id([srec("xsum", 0, 0, None, error="refusal")])
        got = judge_resolved_decisions(ids, records, second, HIGH, LOW)
        self.assertNotIn("pass", got)

    def test_audit_second_records_never_resolve_anything(self):
        pools = build_pools(items_for("xsum", inputs=1))["xsum"]
        jev = [jrec("xsum", 0, r, "unc" if r == 0 else "fail") for r in range(4)]
        audit = [srec("xsum", 0, 0, "pass"), srec("xsum", 0, 1, "pass")]
        result = analyze(
            pools={"xsum": pools}, jev_records=jev, second_uncertain=[], second_audit=audit,
            lexical={i: 1.0 for p in pools.values() for i in p}, high=HIGH, low=LOW,
            bootstrap_samples=20, ks=(1, 4))
        self.assertEqual(result["tasks"]["xsum"]["curves"]["4"]["judge_resolved"]["mean"], 0.0)
        self.assertEqual(result["tasks"]["xsum"]["curves"]["4"]["jev_scored"]["mean"], 0.0)

    def test_errored_items_count_as_not_pass_and_are_reported(self):
        pools = build_pools(items_for("xsum", inputs=2))["xsum"]
        records = by_id([
            jrec("xsum", 0, 0, "error"), jrec("xsum", 0, 1, "skip"), jrec("xsum", 0, 2, "unc"),
            jrec("xsum", 0, 3, "fail"),
            jrec("xsum", 1, 0, "pass"), jrec("xsum", 1, 1, "pass"), jrec("xsum", 1, 2, "pass"),
            # xsum 1 rank 3 has no record at all
        ])
        statuses = {iid: jev_status(records.get(iid), HIGH, LOW)
                    for p in pools.values() for iid in p}
        self.assertEqual(statuses[item_id("xsum", 0, 0)], "errored")
        self.assertEqual(statuses[item_id("xsum", 0, 1)], "skipped")
        self.assertEqual(statuses[item_id("xsum", 0, 2)], "uncertain")
        self.assertEqual(statuses[item_id("xsum", 1, 3)], "missing")
        got = curves("xsum", pools, records, {}, {}, HIGH, LOW, ks=(1, 4), bootstrap_samples=20)
        self.assertEqual(got["4"]["jev_scored"]["mean"], 0.5)
        self.assertEqual(got["4"]["share_pools_with_uncertain"], 0.5)
        self.assertEqual(got["4"]["share_pools_with_errored"], 0.5)
        result = analyze(
            pools={"xsum": pools}, jev_records=list(records.values()), second_uncertain=[],
            second_audit=None, lexical={i: 1.0 for p in pools.values() for i in p},
            high=HIGH, low=LOW, bootstrap_samples=20, ks=(1, 4))
        counts = result["tasks"]["xsum"]["jev_status_counts"]
        self.assertEqual(counts, {"pass": 3, "fail": 1, "uncertain": 1, "errored": 1,
                                  "skipped": 1, "missing": 1})

    def test_reference_equivalent_threshold(self):
        ids = [item_id("wmt14", 0, r) for r in range(5)]
        records = by_id([
            jrec("wmt14", 0, 0, "pass", p_equivalent=HIGH),        # >= high
            jrec("wmt14", 0, 1, "pass", p_equivalent=HIGH - 0.01),
            jrec("wmt14", 0, 2, "pass", p_equivalent=None),
            jrec("wmt14", 0, 3, "error", p_equivalent=0.99),
            jrec("wmt14", 0, 4, "skip", p_equivalent=0.99),
        ])
        got = reference_equivalent_decisions(ids, records, HIGH)
        self.assertEqual(got, ["pass", "not_pass", "not_pass", "not_pass", "not_pass"])


class OracleAndBootstrapTests(unittest.TestCase):
    def test_curve_interval_uses_phase1_bootstrap_and_seeding(self):
        pools = build_pools(items_for("xsum", inputs=4))["xsum"]
        records = by_id([jrec("xsum", i, 0, "pass" if i < 2 else "fail") for i in range(4)]
                        + [jrec("xsum", i, r, "fail") for i in range(4) for r in range(1, 4)])
        got = curves("xsum", pools, records, {}, {}, HIGH, LOW, ks=(4,),
                     bootstrap_samples=50, bootstrap_seed=7)
        expected = bootstrap_mean_interval([1.0, 1.0, 0.0, 0.0], 7 + 4 + 1, 50)
        self.assertEqual(got["4"]["jev_scored"]["lower_95"], expected["lower_95"])
        self.assertEqual(got["4"]["jev_scored"]["upper_95"], expected["upper_95"])
        self.assertEqual(got["4"]["jev_scored"]["mean"], 0.5)

    def test_lexical_oracle_matches_phase1_analysis_on_fixture(self):
        task = "wmt14"
        texts = {0: ["the cat sat", "a cat sat on the mat", "completely different", "cat on mat"],
                 1: ["hello there world", "hello world", "zzz", "hello there"]}
        refs = {0: "the cat sat on the mat", 1: "hello world there"}
        with tempfile.TemporaryDirectory() as temporary:
            run, greedy = Path(temporary) / "run", Path(temporary) / "greedy"
            run.mkdir()
            greedy.mkdir()
            contexts = [{"task": task, "input_id": i, "example_id": f"{task}:test:{i}",
                         "source_text": f"quelle {i}"} for i in range(2)]
            references = [{"task": task, "split": "test", "input_id": i,
                           "example_id": f"{task}:test:{i}", "reference_id": f"{task}:test:{i}",
                           "text": refs[i]} for i in range(2)]
            candidates = [{"candidate_id": item_id(task, i, r), "task": task, "split": "test",
                           "input_id": i, "example_id": f"{task}:test:{i}", "candidate_rank": r,
                           "text": texts[i][r], "generation_duration_seconds": 0.1,
                           "generation_error": None} for i in range(2) for r in range(4)]
            greedy_candidates = [dict(c) for c in candidates if c["candidate_rank"] == 0]
            for directory, rows in ((run, candidates), (greedy, greedy_candidates)):
                for name, data in (("candidates", rows), ("contexts", contexts),
                                   ("references", references)):
                    (directory / f"{name}.jsonl").write_text(
                        "".join(json.dumps(x) + "\n" for x in data), encoding="utf-8")
            (run / "manifest.json").write_text(json.dumps({
                "run_id": "r", "status": "succeeded", "started_utc": "2026-11-13T00:00:00+00:00",
                "ended_utc": "2026-11-13T00:00:02+00:00", "task": task, "split": "test", "k": 4,
                "input_ids": [0, 1], "inputs_sha256": "x", "config_sha256": "c",
                "upstream_commit": "u", "candidate_errors": 0, "generation": {},
                "timings": {"generation_seconds": 0.8}}), encoding="utf-8")
            (greedy / "manifest.json").write_text(json.dumps({
                "run_id": "g", "status": "succeeded", "task": task, "split": "test",
                "greedy_baseline": True}), encoding="utf-8")
            report = analyze_candidate_pool(run, greedy, bootstrap_samples=20)
            lexical = lexical_from_run(task, run, range(2))
        pools = build_pools(items_for(task, inputs=2))[task]
        for k in (1, 4):
            ours = analyze_semantic.lexical_oracle_by_input(pools, lexical, k)
            self.assertAlmostEqual(
                sum(ours.values()) / len(ours),
                report["k_results"][str(k)]["quality"]["sentence_chrf"]["oracle_mean"])


class ThresholdSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.pools = build_pools(items_for("xsum", inputs=2))["xsum"]
        self.records = by_id([jrec("xsum", i, r, "pass") for i in range(2) for r in range(4)])

    def test_axis_neighbours_of_frozen_pair(self):
        got = threshold_sensitivity("xsum", self.pools, self.records, 0.7, 0.3,
                                    ks=(1, 4), bootstrap_samples=10)
        pairs = {(n["high"], n["low"]) for n in got["neighbours"]}
        self.assertEqual(pairs, {(0.6, 0.3), (0.8, 0.3), (0.7, 0.2), (0.7, 0.4)})
        self.assertEqual(got["neighbours"][0]["curves"]["4"]["jev_scored"]["mean"], 1.0)

    def test_corner_has_two_neighbours(self):
        got = threshold_sensitivity("xsum", self.pools, self.records, 0.6, 0.1,
                                    ks=(1,), bootstrap_samples=10)
        self.assertEqual({(n["high"], n["low"]) for n in got["neighbours"]},
                         {(0.7, 0.1), (0.6, 0.2)})

    def test_skips_neighbour_where_low_not_below_high(self):
        got = threshold_sensitivity("xsum", self.pools, self.records, 0.4, 0.3, ks=(1,),
                                    bootstrap_samples=10, grid_high=(0.3, 0.4), grid_low=(0.3, 0.4))
        self.assertEqual(got["neighbours"], [])
        self.assertEqual(len(got["skipped_low_not_below_high"]), 2)

    def test_threshold_change_can_flip_a_decision(self):
        # p_task_valid 0.75 passes at high 0.7 but not 0.8
        rec = jrec("xsum", 0, 0, "pass", p_task_valid=0.75, p_material_error=0.1)
        got = threshold_sensitivity("xsum", {0: [rec["item_id"]]}, by_id([rec]), 0.7, 0.3,
                                    ks=(1,), bootstrap_samples=10)
        means = {(n["high"], n["low"]): n["curves"]["1"]["jev_scored"]["mean"]
                 for n in got["neighbours"]}
        self.assertEqual(means[(0.8, 0.3)], 0.0)
        self.assertEqual(means[(0.6, 0.3)], 1.0)


class ReviewTests(unittest.TestCase):
    def test_agreement_unreviewed_and_cap_omissions(self):
        task = "xsum"
        sample, jev, second = [], [], []
        for r in range(6):
            sample.append({"item_id": item_id(task, 0, r), "task": task,
                           "stratum": "other_pass" if r < 3 else "fail", "weight": 1})
            jev.append(jrec(task, 0, r, "pass" if r < 3 else "fail"))
            second.append(srec(task, 0, r, "fail" if r < 3 else "pass"))  # all 6 disagree
        queue = [item_id(task, 0, r) for r in range(4)]  # cap left two out
        verdicts = [
            {"item_id": queue[0], "verdict": "error", "note": "", "reviewed_utc": "t"},
            {"item_id": queue[1], "verdict": "correct", "note": "", "reviewed_utc": "t"},
            {"item_id": queue[3], "verdict": "cannot_tell", "note": "", "reviewed_utc": "t"},
            {"item_id": queue[3], "verdict": "correct", "note": "", "reviewed_utc": "t2"},
        ]
        out = review_outcomes(queue, verdicts, sample, by_id(jev), by_id(second), HIGH, LOW)
        rows = {r["item_id"]: r for r in out["items"]}
        # queue[0] jev pass, second fail, owner says error -> second
        self.assertEqual(rows[queue[0]]["agreed_with"], "second")
        self.assertEqual(rows[queue[1]]["agreed_with"], "jev")
        self.assertIsNone(rows[queue[2]]["verdict"])
        self.assertEqual(rows[queue[3]]["verdict"], "correct")  # last verdict wins
        self.assertEqual(rows[queue[3]]["agreed_with"], "second")  # jev fail, second pass
        self.assertEqual(out["queued"], 4)
        self.assertEqual(out["reviewed"], 3)
        self.assertEqual(out["unreviewed"], 1)
        self.assertEqual(out["agreed_with_counts"], {"jev": 1, "second": 2, "neither": 0})
        self.assertEqual(out["disagreements_left_out_by_cap"], {"xsum": 2})
        self.assertIn("small sample", out["sample_size_note"])

    def test_review_not_available_when_no_verdicts(self):
        out = review_outcomes(None, None, None, {}, {}, HIGH, LOW)
        self.assertEqual(out["status"], "not available")


class SpendTests(unittest.TestCase):
    def test_per_judge_and_stage_excluding_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jdir, sdir = root / "p14-jev-pilot-v1", root / "p14-second-audit-v1"
            jdir.mkdir()
            sdir.mkdir()
            jrows = [
                {"item_id": "a", "judge": "jev", "input_tokens": 100, "cost_usd": 0.1, "latency_s": 1.0,
                 "reused_from": None, "skip_reason": None, "error": None},
                {"item_id": "b", "judge": "jev", "input_tokens": 100, "cost_usd": 0.1, "latency_s": 3.0,
                 "reused_from": None, "skip_reason": None, "error": None},
                {"item_id": "c", "judge": "jev", "input_tokens": 100, "cost_usd": 0.0, "latency_s": None,
                 "reused_from": "a", "skip_reason": None, "error": None},
                {"item_id": "d", "judge": "jev", "input_tokens": None, "cost_usd": 0.0, "latency_s": None,
                 "reused_from": None, "skip_reason": "generation_error", "error": None},
            ]
            srows = [{"item_id": "a", "judge": "second", "input_tokens": 1000, "output_tokens": 400,
                      "cost_usd": 0.5, "batch_id": "b1", "error": None},
                     {"item_id": "b", "judge": "second", "input_tokens": 1000, "output_tokens": 600,
                      "cost_usd": 0.7, "batch_id": "b1", "error": "refusal"}]
            (jdir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in jrows), encoding="utf-8")
            (sdir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in srows), encoding="utf-8")
            got = spend_summary([jdir / "records.jsonl", sdir / "records.jsonl",
                                 root / "p14-missing" / "records.jsonl"])
        jev = got["stages"]["p14-jev-pilot-v1"]
        self.assertEqual(jev["judge"], "jev")
        self.assertEqual(jev["requests"], 2)
        self.assertEqual(jev["input_tokens"], 200)
        self.assertAlmostEqual(jev["cost_usd"], 0.2)
        self.assertEqual(jev["latency_mean_s"], 2.0)
        self.assertEqual(jev["latency_p95_s"], 3.0)
        sec = got["stages"]["p14-second-audit-v1"]
        self.assertEqual((sec["requests"], sec["input_tokens"], sec["output_tokens"]), (2, 2000, 1000))
        self.assertIsNone(sec["latency_mean_s"])
        self.assertAlmostEqual(got["per_judge"]["second"]["cost_usd"], 1.2)
        self.assertEqual(got["not_available"], [str(root / "p14-missing" / "records.jsonl")])


class CliTests(unittest.TestCase):
    def test_refuses_out_outside_runs_p14(self):
        self.assertEqual(main(["--out", "somewhere/else"]), 2)

    def test_missing_required_file_fails_clearly(self):
        with tempfile.TemporaryDirectory() as temporary:
            code = main(["--out", "runs/p14-semantic-analysis-test",
                         "--jev-records", str(Path(temporary) / "nope.jsonl")])
        self.assertEqual(code, 2)

    def test_output_never_uses_the_word_verified(self):
        pools = build_pools(items_for("xsum", inputs=1))["xsum"]
        result = analyze(pools={"xsum": pools}, jev_records=[jrec("xsum", 0, 0, "pass")],
                         second_uncertain=[], second_audit=None,
                         lexical={i: 1.0 for p in pools.values() for i in p},
                         high=HIGH, low=LOW, bootstrap_samples=10, ks=(1,))
        self.assertNotIn("verified", json.dumps(result).lower())
        self.assertEqual(result["labels"], {
            "jev_scored": "Jev-scored", "judge_resolved": "judge-resolved",
            "owner_reviewed": "owner-reviewed"})


if __name__ == "__main__":
    unittest.main()
