import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_semantic
import judge_jev
import judge_second
from audit_sample import build_review_queue, select_audit
from semantic_protocol import JUDGES, TASKS, protocol_hash, request_hash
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
        got = curves("xsum", {0: pools["xsum"][0]}, records, {}, None, HIGH, LOW, ks=(1, 4),
                     bootstrap_samples=20)
        self.assertEqual(got["1"]["jev_scored"]["mean"], 0.0)
        self.assertEqual(got["4"]["jev_scored"]["mean"], 1.0)


class DecisionTests(unittest.TestCase):
    def test_uncertain_never_counts_as_pass(self):
        pools = build_pools(items_for("xsum", inputs=2))["xsum"]
        records = by_id([jrec("xsum", 0, r, "unc") for r in range(4)]
                        + [jrec("xsum", 1, 0, "pass")]
                        + [jrec("xsum", 1, r, "fail") for r in range(1, 4)])
        got = curves("xsum", pools, records, {}, None, HIGH, LOW, ks=(1, 4), bootstrap_samples=20)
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
        got = curves("xsum", pools, records, {}, None, HIGH, LOW, ks=(1, 4), bootstrap_samples=20)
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
        got = reference_equivalent_decisions(ids, records, HIGH, LOW)
        self.assertEqual(got, ["pass", "not_pass", "not_pass", "not_pass", "not_pass"])

    def test_reference_equivalent_requires_no_material_error(self):
        # Covering the reference is not enough: a candidate that adds an unsupported
        # claim (the borrowed_sentence pattern) must not count as equivalent.
        ids = [item_id("xsum", 0, r) for r in range(4)]
        records = by_id([
            jrec("xsum", 0, 0, "fail", p_equivalent=0.99),                   # error 0.95
            jrec("xsum", 0, 1, "pass", p_equivalent=0.99, p_material_error=LOW),  # boundary
            jrec("xsum", 0, 2, "pass", p_equivalent=0.99,
                 p_material_error=LOW + 0.01),
            jrec("xsum", 0, 3, "pass", p_equivalent=0.99, p_material_error=None),
        ])
        got = reference_equivalent_decisions(ids, records, HIGH, LOW)
        self.assertEqual(got, ["not_pass", "pass", "not_pass", "not_pass"])


class OracleAndBootstrapTests(unittest.TestCase):
    def test_curve_interval_uses_phase1_bootstrap_and_seeding(self):
        pools = build_pools(items_for("xsum", inputs=4))["xsum"]
        records = by_id([jrec("xsum", i, 0, "pass" if i < 2 else "fail") for i in range(4)]
                        + [jrec("xsum", i, r, "fail") for i in range(4) for r in range(1, 4)])
        got = curves("xsum", pools, records, {}, None, HIGH, LOW, ks=(4,),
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
        self.assertEqual(out["adjusted_confident_error"]["status"], "not available")

    def review_fixture(self):
        task = "xsum"
        sample, jev, second = [], [], []
        for r in range(6):
            sample.append({"item_id": item_id(task, 0, r), "task": task,
                           "stratum": "other_pass" if r < 3 else "fail", "weight": 1})
            jev.append(jrec(task, 0, r, "pass" if r < 3 else "fail"))
            second.append(srec(task, 0, r, "fail" if r < 3 else "pass"))
        queue = [item_id(task, 0, r) for r in range(5)]
        verdicts = [  # r0 jev pass/second fail; r3, r4 jev fail/second pass
            {"item_id": queue[0], "verdict": "error"},        # against jev
            {"item_id": queue[1], "verdict": "correct"},      # against second
            {"item_id": queue[2], "verdict": "cannot_tell"},  # not counted in n
            {"item_id": queue[3], "verdict": "correct"},      # against jev
            {"item_id": queue[4], "verdict": "error"},        # against second
        ]
        return queue, verdicts, sample, by_id(jev), by_id(second)

    def test_adjusted_confident_error_is_computed_per_task_and_judge(self):
        queue, verdicts, sample, jev, second = self.review_fixture()
        out = review_outcomes(queue, verdicts, sample, jev, second, HIGH, LOW,
                              disagreement_by_task={"xsum": {"weighted_rate": 0.3}})
        adj = out["adjusted_confident_error"]
        self.assertIn("lower bound", adj["formula"])
        j, s = adj["tasks"]["xsum"]["jev"], adj["tasks"]["xsum"]["second"]
        self.assertEqual((j["n"], j["n_against"]), (4, 2))
        self.assertEqual((s["n"], s["n_against"]), (4, 2))
        self.assertAlmostEqual(j["adjusted_confident_error"], 2 / 4 * 0.3)
        self.assertIn("n=4", j["note"])
        self.assertEqual(adj["tasks"]["wmt14"]["jev"]["status"], "not available")
        verdicts[4]["verdict"] = "correct"  # now against jev
        out = review_outcomes(queue, verdicts, sample, jev, second, HIGH, LOW,
                              disagreement_by_task={"xsum": {"weighted_rate": 0.3}})
        tasks = out["adjusted_confident_error"]["tasks"]["xsum"]
        self.assertEqual((tasks["jev"]["n_against"], tasks["second"]["n_against"]), (3, 1))

    def test_adjusted_confident_error_not_available_without_rate_or_audit(self):
        queue, verdicts, sample, jev, second = self.review_fixture()
        out = review_outcomes(queue, verdicts, sample, jev, second, HIGH, LOW)
        self.assertEqual(out["adjusted_confident_error"]["tasks"]["xsum"]["jev"]["status"], "not available")
        out = review_outcomes(queue, verdicts, sample, jev, None, HIGH, LOW,
                              disagreement_by_task={"xsum": {"weighted_rate": 0.3}})
        self.assertEqual(out["adjusted_confident_error"]["tasks"]["xsum"]["second"]["status"],
                         "not available")


class SpendTests(unittest.TestCase):
    def test_cache_attempts_counted_once_each_excluding_reused_and_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jdir, sdir = root / "p14-jev-pilot-v1", root / "p14-second-audit-v1"
            jdir.mkdir()
            sdir.mkdir()
            jrows = [
                # item a: errored first attempt, then a successful retry -> two paid attempts
                {"item_id": "a", "judge": "jev", "input_tokens": 100, "cost_usd": 0.1, "latency_s": 1.0,
                 "reused_from": None, "skip_reason": None, "error": "TypeSafeAPIError: 500"},
                {"item_id": "a", "judge": "jev", "input_tokens": 100, "cost_usd": 0.1, "latency_s": 3.0,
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
            write_jsonl(jdir / "cache.jsonl", jrows)
            write_jsonl(sdir / "cache.jsonl", srows)
            # records.jsonl (final view) must not be what spend reads
            write_jsonl(jdir / "records.jsonl", [jrows[1]])
            got = spend_summary([jdir / "cache.jsonl", sdir / "cache.jsonl",
                                 root / "p14-missing" / "cache.jsonl"])
        jev = got["stages"]["p14-jev-pilot-v1"]
        self.assertEqual(jev["judge"], "jev")
        self.assertEqual(jev["requests"], 2)
        self.assertEqual(jev["errored_requests"], 1)
        self.assertEqual(jev["input_tokens"], 200)
        self.assertAlmostEqual(jev["cost_usd"], 0.2)
        self.assertEqual(jev["latency_mean_s"], 2.0)
        self.assertEqual(jev["latency_p95_s"], 3.0)
        sec = got["stages"]["p14-second-audit-v1"]
        self.assertEqual((sec["requests"], sec["input_tokens"], sec["output_tokens"]), (2, 2000, 1000))
        self.assertIsNone(sec["latency_mean_s"])
        self.assertAlmostEqual(got["per_judge"]["second"]["cost_usd"], 1.2)
        self.assertEqual(got["not_available"], [str(root / "p14-missing" / "cache.jsonl")])


class ProbeSpendTests(unittest.TestCase):
    def test_probe_stages_and_split_caches_are_included_and_labelled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {"item_id": "a", "judge": "jev", "input_tokens": 10, "cost_usd": 0.5,
                   "reused_from": None, "skip_reason": None, "error": None}
            write_jsonl(root / "p14-jev-pilot-v1" / "cache.jsonl", [row])
            write_jsonl(root / "p14-jev-probe-v1" / "cache.jsonl", [row])
            write_jsonl(root / "p14-jev-probe-v1" / "cache-split.jsonl", [row, row])
            write_jsonl(root / "p14-second-probe-v1" / "cache.jsonl",
                        [dict(row, judge="second", output_tokens=7, cost_usd=0.25)])
            got = spend_summary(
                [root / "p14-jev-pilot-v1" / "cache.jsonl"],
                optional_paths=[root / "p14-jev-probe-v1" / "cache.jsonl",
                                root / "p14-jev-probe-v1" / "cache-split.jsonl",
                                root / "p14-second-probe-v1" / "cache.jsonl",
                                root / "p14-jev-pilot-v1" / "cache-split.jsonl"])  # absent
        stages = got["stages"]
        self.assertEqual(set(stages), {"p14-jev-pilot-v1", "p14-jev-probe-v1",
                                       "p14-jev-probe-v1:split", "p14-second-probe-v1"})
        self.assertFalse(stages["p14-jev-pilot-v1"]["probe"])
        for name in ("p14-jev-probe-v1", "p14-jev-probe-v1:split", "p14-second-probe-v1"):
            self.assertTrue(stages[name]["probe"], name)
        self.assertEqual(stages["p14-jev-probe-v1:split"]["requests"], 2)
        self.assertEqual(stages["p14-second-probe-v1"]["judge"], "second")
        self.assertAlmostEqual(got["per_judge"]["jev"]["cost_usd"], 2.0)
        self.assertEqual(got["not_available"], [])


class ReviewAgreementAvailabilityTests(unittest.TestCase):
    def test_no_audit_records_means_agreement_not_available(self):
        queue = [item_id("xsum", 0, 0)]
        verdicts = [{"item_id": queue[0], "verdict": "correct", "reviewed_utc": "t"}]
        out = review_outcomes(queue, verdicts, [], by_id([jrec("xsum", 0, 0, "pass")]), None, HIGH, LOW)
        self.assertEqual(out["agreed_with_counts"]["status"], "not available")
        self.assertEqual(out["verdict_counts"], {"correct": 1})
        self.assertEqual(out["reviewed"], 1)
        self.assertIsNone(out["items"][0]["agreed_with"])


# ---- end-to-end fixture root ---------------------------------------------------------

E_HIGH, E_LOW = 0.7, 0.3
# kind per (input, rank); same layout for both tasks.
LAYOUT = {(0, 0): "pass", (0, 1): "fail", (0, 2): "unc", (0, 3): "error",
          (1, 0): "unc", (1, 1): "fail", (1, 2): "pass", (1, 3): "pass"}
SECOND_UNCERTAIN = {(0, 2): "pass", (0, 3): "fail", (1, 0): "pass"}
AUDIT_FLIPS = {(0, 0), (0, 1)}  # xsum items where the audit second judge disagrees with Jev


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def fixture_data():
    """Records built with the real judge modules' _base_record, so field names are real."""
    jev, lexical, items = [], {}, []
    for task in ("xsum", "wmt14"):
        for (i, r), kind in LAYOUT.items():
            item = {"item_id": item_id(task, i, r), "task": task, "input_id": i, "candidate_rank": r}
            items.append(item)
            rec = judge_jev._base_record(item)
            p = {"pass": PASS, "fail": FAIL, "unc": UNC}.get(kind)
            if p:
                rec.update(p_task_valid=p[0], p_material_error=p[1],
                           p_equivalent=0.9 if kind == "pass" else 0.1, input_tokens=50,
                           cost_usd=0.001, latency_s=0.5)
            else:
                rec.update(error="boom")
            jev.append(rec)
            lexical[item["item_id"]] = 10.0 * (r + 1) + i
    return items, jev, lexical


def second_record(item, decision):
    rec = judge_second._base_record(item, batch_id="b1")
    rec.update(decision=decision, input_tokens=1000, output_tokens=200, cost_usd=0.003)
    return rec


def write_fixture_root(root):
    items, jev, lexical = fixture_data()
    by_item = {it["item_id"]: it for it in items}
    protocol = {"high": E_HIGH, "low": E_LOW, "protocol_hash": protocol_hash(E_HIGH, E_LOW),
                "request_hash": {j: {t: request_hash(j, t) for t in TASKS} for j in JUDGES}}
    (root / "configs" / "phase1").mkdir(parents=True)
    (root / "configs" / "phase1" / "semantic-protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    cal = root / "runs" / "p14-calibration-v1"
    cal.mkdir(parents=True)
    (cal / "calibration.json").write_text(json.dumps({
        "chosen": [E_HIGH, E_LOW], "max_false_pass": 0.02, "calibration_set_sha256": "x",
        "table": [{"high": E_HIGH, "low": E_LOW, "task": "xsum", "n_false_pass": 0}],
        "second_judge_false_pass": {"xsum": {"all": {"n": 3, "false_pass": 0}}}}), encoding="utf-8")
    jdir = root / "runs" / "p14-jev-pilot-v1"
    write_jsonl(jdir / "records.jsonl", jev)
    retry = dict(jev[3], error="TypeSafeAPIError: retried", cost_usd=0.001)  # earlier failed attempt
    write_jsonl(jdir / "cache.jsonl", [retry] + jev)
    unc = [second_record(by_item[item_id(t, i, r)], d)
           for t in ("xsum", "wmt14") for (i, r), d in SECOND_UNCERTAIN.items()]
    write_jsonl(root / "runs" / "p14-second-uncertain-v1" / "records.jsonl", unc)
    write_jsonl(root / "runs" / "p14-second-uncertain-v1" / "cache.jsonl", unc)
    jev_by_id = {r["item_id"]: r for r in jev}
    sample = select_audit(jev, lexical, E_HIGH, E_LOW, seed=1, sizes=(5, 5, 5))
    audit = []
    for row in sample:
        status = jev_status(jev_by_id[row["item_id"]], E_HIGH, E_LOW)
        parts = row["item_id"].split(":")
        key = (int(parts[2]), int(parts[4]))
        flip = row["task"] == "xsum" and key in AUDIT_FLIPS
        audit.append(second_record(by_item[row["item_id"]],
                                   ({"pass": "fail", "fail": "pass"}[status] if flip else status)))
    write_jsonl(root / "runs" / "p14-audit-v1" / "sample.jsonl", sample)
    write_jsonl(root / "runs" / "p14-second-audit-v1" / "records.jsonl", audit)
    write_jsonl(root / "runs" / "p14-second-audit-v1" / "cache.jsonl", audit)
    decisions = {r["item_id"]: jev_status(r, E_HIGH, E_LOW) for r in jev}
    queue = build_review_queue(sample, decisions, by_id(audit))
    (root / "runs" / "p14-audit-v1" / "queue.json").write_text(json.dumps(queue), encoding="utf-8")
    write_jsonl(root / "runs" / "p14-review-v1" / "verdicts.jsonl", [
        {"item_id": item_id("xsum", 0, 0), "verdict": "error", "note": "n", "reviewed_utc": "t"}])
    return items, lexical, queue


class EndToEndTests(unittest.TestCase):
    def run_main(self, root, mutate=None, argv=()):
        items, lexical, _ = write_fixture_root(root)
        if mutate:
            mutate(root)
        pools = build_pools(items)
        names = ("load_pilot", "EXPECTED_INPUTS", "EXPECTED_CANDIDATES", "K_VALUES")
        saved = {n: getattr(analyze_semantic, n) for n in names}
        analyze_semantic.load_pilot = lambda tasks=analyze_semantic.TASKS, input_ids=None: (pools, lexical)
        analyze_semantic.EXPECTED_INPUTS, analyze_semantic.EXPECTED_CANDIDATES = (0, 1), 4
        analyze_semantic.K_VALUES = (1, 4)
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = main(["--bootstrap-samples", "20", *argv], root=root)
        finally:
            for n, v in saved.items():
                setattr(analyze_semantic, n, v)
        return code, err.getvalue()

    def output(self, root):
        return json.loads((root / "runs" / "p14-semantic-analysis-v1" / "semantic-analysis.json")
                          .read_text(encoding="utf-8"))

    def test_main_writes_analysis_with_correct_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code, err = self.run_main(root)
            self.assertEqual(code, 0, err)
            out = self.output(root)
        x = out["tasks"]["xsum"]
        self.assertEqual(x["jev_status_counts"], {"pass": 3, "fail": 2, "uncertain": 2, "errored": 1,
                                                   "skipped": 0, "missing": 0})
        self.assertEqual(x["second_uncertain_records"], 3)
        c1, c4 = x["curves"]["1"], x["curves"]["4"]
        self.assertEqual(c1["lexical_oracle"]["mean"], 10.5)
        self.assertEqual(c4["lexical_oracle"]["mean"], 40.5)
        self.assertEqual(c1["jev_scored"]["mean"], 0.5)      # input 1 rank 0 is uncertain
        self.assertEqual(c1["judge_resolved"]["mean"], 1.0)  # second judge resolves it to pass
        self.assertEqual(c1["reference_equivalent"]["mean"], 0.5)
        self.assertEqual(c4["jev_scored"]["mean"], 1.0)
        self.assertEqual(c1["share_pools_with_uncertain"], 0.5)
        self.assertEqual(c4["share_pools_with_uncertain"], 1.0)
        self.assertEqual(c4["share_pools_with_errored"], 0.5)
        self.assertTrue(x["threshold_sensitivity"]["neighbours"])
        self.assertEqual(out["tasks"]["wmt14"]["curves"]["1"]["lexical_oracle"]["mean"], 10.5)
        self.assertEqual(out["protocol"]["high"], E_HIGH)
        self.assertTrue(out["calibration"]["jev_false_pass_table"])
        rw = out["reweighted_disagreement"]
        self.assertEqual(rw["unweighted"], {"disagreements": 2, "confident": 10})
        self.assertAlmostEqual(rw["weighted_rate"], 0.2)
        ro = out["review_outcomes"]
        self.assertEqual((ro["queued"], ro["reviewed"], ro["unreviewed"]), (2, 1, 1))
        self.assertEqual(ro["agreed_with_counts"], {"jev": 0, "second": 1, "neither": 0})
        self.assertEqual(ro["disagreements_left_out_by_cap"], {})
        spend = out["spend"]
        jev_stage = spend["stages"]["p14-jev-pilot-v1"]
        self.assertEqual(jev_stage["requests"], 17)  # 16 records + 1 earlier failed attempt
        self.assertEqual(jev_stage["errored_requests"], 3)
        self.assertEqual(spend["stages"]["p14-second-uncertain-v1"]["requests"], 6)
        self.assertEqual(spend["stages"]["p14-second-audit-v1"]["requests"], 10)
        self.assertGreater(spend["per_judge"]["second"]["cost_usd"], 0)
        self.assertIn("p14-jev-calibration-v1", " ".join(spend["not_available"]))

    def test_review_agreement_not_available_without_audit_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def drop_audit(r):
                (r / "runs" / "p14-second-audit-v1" / "records.jsonl").unlink()
            code, err = self.run_main(root, drop_audit)
            self.assertEqual(code, 0, err)
            ro = self.output(root)["review_outcomes"]
        self.assertEqual(ro["agreed_with_counts"]["status"], "not available")
        self.assertEqual(ro["verdict_counts"], {"error": 1})
        self.assertTrue(all(r["agreed_with"] is None for r in ro["items"]))
        self.assertEqual(ro["disagreements_left_out_by_cap"]["status"], "not available")

    def test_protocol_must_match_calibration_chosen(self):
        with tempfile.TemporaryDirectory() as temporary:
            def change(r):
                path = r / "runs" / "p14-calibration-v1" / "calibration.json"
                cal = json.loads(path.read_text())
                cal["chosen"] = [0.8, E_LOW]
                path.write_text(json.dumps(cal))
            code, err = self.run_main(Path(temporary), change)
        self.assertEqual(code, 2)
        self.assertIn("differs from calibration.json", err)

    def test_protocol_hash_must_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            def change(r):
                path = r / "configs" / "phase1" / "semantic-protocol.json"
                proto = json.loads(path.read_text())
                proto["protocol_hash"] = "deadbeef"
                path.write_text(json.dumps(proto))
            code, err = self.run_main(Path(temporary), change)
        self.assertEqual(code, 2)
        self.assertIn("protocol_hash", err)

    def test_stale_request_hash_in_records_refuses_with_counts(self):
        for rel in ("p14-jev-pilot-v1", "p14-second-uncertain-v1", "p14-second-audit-v1"):
            with tempfile.TemporaryDirectory() as temporary:
                def change(r, rel=rel):
                    path = r / "runs" / rel / "records.jsonl"
                    rows = [json.loads(l) for l in path.read_text().splitlines()]
                    rows[0]["request_hash"] = "0" * 64
                    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
                code, err = self.run_main(Path(temporary), change)
            self.assertEqual(code, 2, rel)
            self.assertIn("request_hash", err)
            self.assertIn(": 1 of ", err)

    def test_protocol_request_hash_must_match_current(self):
        with tempfile.TemporaryDirectory() as temporary:
            def change(r):
                path = r / "configs" / "phase1" / "semantic-protocol.json"
                proto = json.loads(path.read_text())
                proto["request_hash"]["second"]["wmt14"] = "0" * 64
                path.write_text(json.dumps(proto))
            code, err = self.run_main(Path(temporary), change)
        self.assertEqual(code, 2)
        self.assertIn("request_hash[second]", err)

    def test_missing_jev_records_refuse_unless_allowed(self):
        def drop(r):
            path = r / "runs" / "p14-jev-pilot-v1" / "records.jsonl"
            rows = path.read_text().splitlines()
            path.write_text("\n".join(rows[1:]) + "\n")
        with tempfile.TemporaryDirectory() as temporary:
            code, err = self.run_main(Path(temporary), drop)
        self.assertEqual(code, 2)
        self.assertIn("missing expected items", err)
        self.assertIn("'xsum': 1", err)
        with tempfile.TemporaryDirectory() as temporary:
            code, err = self.run_main(Path(temporary), drop, argv=("--allow-missing",))
            self.assertEqual(code, 0, err)
            counts = self.output(Path(temporary))["tasks"]["xsum"]["jev_status_counts"]
        self.assertEqual(counts["missing"], 1)

    def test_wrong_pool_shape_fails_with_task_and_input(self):
        pools = {"xsum": {0: ["a"] * 4, 1: ["a"] * 3}, "wmt14": {0: ["a"] * 4, 1: ["a"] * 4}}
        with self.assertRaises(analyze_semantic.AnalysisInputError) as caught:
            analyze_semantic.validate_pools(pools, input_ids=(0, 1), candidates=4)
        self.assertIn("task xsum, input 1", str(caught.exception))
        with self.assertRaises(analyze_semantic.AnalysisInputError) as caught:
            analyze_semantic.validate_pools({"xsum": {0: ["a"] * 4}, "wmt14": {}},
                                            input_ids=(0, 1), candidates=4)
        self.assertIn("task xsum", str(caught.exception))

    def test_main_reports_wrong_pool_shape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            items, lexical, _ = write_fixture_root(root)
            pools = build_pools([i for i in items if not (i["task"] == "xsum" and i["input_id"] == 1
                                                          and i["candidate_rank"] == 3)])
            saved = (analyze_semantic.load_pilot, analyze_semantic.EXPECTED_INPUTS,
                     analyze_semantic.EXPECTED_CANDIDATES)
            analyze_semantic.load_pilot = lambda tasks=analyze_semantic.TASKS, input_ids=None: (pools, lexical)
            analyze_semantic.EXPECTED_INPUTS, analyze_semantic.EXPECTED_CANDIDATES = (0, 1), 4
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err):
                    code = main([], root=root)
            finally:
                (analyze_semantic.load_pilot, analyze_semantic.EXPECTED_INPUTS,
                 analyze_semantic.EXPECTED_CANDIDATES) = saved
        self.assertEqual(code, 2)
        self.assertIn("task xsum, input 1", err.getvalue())


class CliTests(unittest.TestCase):
    def test_refuses_out_outside_runs_p14(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--out", "somewhere/else"]), 2)

    def test_missing_required_file_fails_clearly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture_root(root)
            (root / "runs" / "p14-jev-pilot-v1" / "records.jsonl").unlink()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = main([], root=root)
        self.assertEqual(code, 2)
        self.assertIn("Jev pilot records", err.getvalue())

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
        curves_1 = result["tasks"]["xsum"]["curves"]["1"]
        self.assertEqual(curves_1["lexical_oracle"]["unit"], "metric points (0-100 scale)")
        self.assertEqual(curves_1["jev_scored"]["unit"], "rate (0-1)")


if __name__ == "__main__":
    unittest.main()
