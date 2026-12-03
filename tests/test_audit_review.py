import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_sample
import review_disagreements
from audit_sample import (
    build_review_queue, reweighted_disagreement, select_audit, stratum_populations,
)

HIGH, LOW = 0.8, 0.2


def jev(item_id, task, input_id, kind, **extra):
    p = {"pass": (0.9, 0.05), "fail": (0.05, 0.9), "uncertain": (0.5, 0.5)}.get(kind, (None, None))
    rec = {"item_id": item_id, "task": task, "input_id": input_id, "candidate_rank": 0,
           "p_task_valid": p[0], "p_material_error": p[1], "p_equivalent": None,
           "error": None, "skip_reason": None, "reused_from": None}
    rec.update(extra)
    return rec


def population():
    """Per task: 10 inputs x 10 ranks. ranks 0-4 low-lexical pass, 5 other pass, 6-7 fail,
    8 uncertain, 9 errored. Lexical score = rank, so the per-input median is 4.5."""
    records, lexical = [], {}
    for task in ("xsum", "wmt14"):
        for i in range(10):
            for r in range(10):
                iid = f"{task}:test:{i}:candidate:{r}"
                kind = "pass" if r <= 5 else "fail" if r <= 7 else "uncertain" if r == 8 else "error"
                extra = {"error": "boom"} if kind == "error" else {}
                records.append(jev(iid, task, i, kind, candidate_rank=r, **extra))
                lexical[iid] = float(r)
    return records, lexical


class SelectAuditTests(unittest.TestCase):
    def test_strata_sizes_and_weights(self):
        records, lexical = population()
        rows = select_audit(records, lexical, HIGH, LOW, seed=1, sizes=(5, 3, 3))
        for task in ("xsum", "wmt14"):
            for stratum, n, pop in (("low_lexical_pass", 5, 50), ("other_pass", 3, 10), ("fail", 3, 20)):
                got = [r for r in rows if r["task"] == task and r["stratum"] == stratum]
                self.assertEqual(len(got), n)
                for r in got:
                    self.assertAlmostEqual(r["weight"], pop / n)
                    self.assertEqual(set(r), {"item_id", "task", "stratum", "weight"})
        self.assertEqual(len({r["item_id"] for r in rows}), len(rows))

    def test_small_stratum_taken_whole_with_weight_one(self):
        records, lexical = population()
        rows = select_audit(records, lexical, HIGH, LOW, seed=1, sizes=(5, 50, 50))
        other = [r for r in rows if r["task"] == "xsum" and r["stratum"] == "other_pass"]
        self.assertEqual(len(other), 10)
        self.assertTrue(all(r["weight"] == 1 for r in other))
        fail = [r for r in rows if r["task"] == "wmt14" and r["stratum"] == "fail"]
        self.assertEqual(len(fail), 20)
        self.assertTrue(all(r["weight"] == 1 for r in fail))

    def test_sampling_is_seeded(self):
        records, lexical = population()
        a = select_audit(records, lexical, HIGH, LOW, seed=7, sizes=(5, 3, 3))
        b = select_audit(list(reversed(records)), lexical, HIGH, LOW, seed=7, sizes=(5, 3, 3))
        c = select_audit(records, lexical, HIGH, LOW, seed=8, sizes=(5, 3, 3))
        self.assertEqual(a, b)
        self.assertNotEqual([r["item_id"] for r in a], [r["item_id"] for r in c])

    def test_only_confident_unskipped_verdicts_sampled_and_reused_allowed(self):
        records = [
            jev("t:a", "xsum", 0, "pass"), jev("t:b", "xsum", 0, "uncertain"),
            jev("t:c", "xsum", 0, "pass", error="boom"),
            jev("t:d", "xsum", 0, "pass", skip_reason="generation_error"),
            jev("t:e", "xsum", 0, "fail", reused_from="t:a"),
        ]
        rows = select_audit(records, {}, HIGH, LOW, seed=1)
        self.assertEqual({r["item_id"] for r in rows}, {"t:a", "t:e"})

    def test_median_is_per_input_strict_and_missing_lexical_is_other_pass(self):
        records = [jev(f"x:{i}:{r}", "xsum", i, "pass") for i in (0, 1) for r in range(3)]
        records.append(jev("x:9:0", "xsum", 9, "pass"))  # no lexical score
        lexical = {"x:0:0": 1.0, "x:0:1": 2.0, "x:0:2": 3.0,
                   "x:1:0": 10.0, "x:1:1": 20.0, "x:1:2": 30.0}
        rows = {r["item_id"]: r["stratum"] for r in select_audit(records, lexical, HIGH, LOW, seed=1)}
        self.assertEqual(rows["x:0:0"], "low_lexical_pass")
        self.assertEqual(rows["x:0:1"], "other_pass")   # equal to the median is not below it
        self.assertEqual(rows["x:1:0"], "low_lexical_pass")  # not compared with input 0
        self.assertEqual(rows["x:9:0"], "other_pass")
        pops = stratum_populations(records, lexical, HIGH, LOW)
        self.assertEqual(pops["xsum"]["other_pass"], 5)
        self.assertEqual(pops["xsum"]["no_lexical_pass"], 1)


class ReweightTests(unittest.TestCase):
    def test_reweighting_matches_hand_computed_example(self):
        sample = [
            {"item_id": "a1", "task": "xsum", "stratum": "low_lexical_pass", "weight": 50},
            {"item_id": "a2", "task": "xsum", "stratum": "low_lexical_pass", "weight": 50},
            {"item_id": "b1", "task": "xsum", "stratum": "fail", "weight": 5},
            {"item_id": "b2", "task": "xsum", "stratum": "fail", "weight": 5},
            {"item_id": "b3", "task": "xsum", "stratum": "fail", "weight": 5},
            {"item_id": "b4", "task": "xsum", "stratum": "fail", "weight": 5},
        ]
        second = {
            "a1": {"decision": "fail"}, "a2": {"decision": "pass"},
            "b1": {"decision": "pass"}, "b2": {"decision": "fail"},
            "b3": {"decision": None, "error": "refusal"},
            "b4": {"decision": "uncertain"},
        }
        result = reweighted_disagreement(sample, second)
        self.assertAlmostEqual(result["weighted_rate"], (50 * 1 + 5 * 1) / (50 * 2 + 5 * 2))
        self.assertAlmostEqual(result["per_stratum"]["low_lexical_pass"]["weighted_rate"], 0.5)
        self.assertEqual(result["unweighted"]["disagreements"], 2)
        self.assertEqual(result["unweighted"]["confident"], 4)
        self.assertEqual(result["second_errors"], 1)
        self.assertEqual(result["second_uncertain"], 1)


def disagreement_fixture():
    sample, second, jev_by_id = [], {}, {}
    for task in ("xsum", "wmt14"):
        for n in range(40):
            iid = f"{task}:{n}"
            sample.append({"item_id": iid, "task": task, "stratum": "fail", "weight": 1})
            jev_by_id[iid] = "fail"
            second[iid] = {"decision": "pass"}      # confident disagreement
        for n in range(5):
            iid = f"{task}:agree{n}"
            sample.append({"item_id": iid, "task": task, "stratum": "fail", "weight": 1})
            jev_by_id[iid] = "fail"
            second[iid] = {"decision": "fail"}
        iid = f"{task}:err"
        sample.append({"item_id": iid, "task": task, "stratum": "fail", "weight": 1})
        jev_by_id[iid] = "fail"
        second[iid] = {"decision": None, "error": "refusal"}
        iid = f"{task}:unc"
        sample.append({"item_id": iid, "task": task, "stratum": "fail", "weight": 1})
        jev_by_id[iid] = "fail"
        second[iid] = {"decision": "uncertain"}
    return sample, jev_by_id, second


class QueueTests(unittest.TestCase):
    def test_queue_only_confident_disagreements_capped(self):
        sample, jev_by_id, second = disagreement_fixture()
        queue = build_review_queue(sample, jev_by_id, second, cap=30, seed=3)
        self.assertEqual(len(queue), 60)
        self.assertEqual(len([q for q in queue if q.startswith("xsum:")]), 30)
        self.assertEqual(len([q for q in queue if q.startswith("wmt14:")]), 30)
        for q in queue:
            self.assertNotIn("agree", q)
            self.assertNotIn("err", q)
            self.assertNotIn("unc", q)
        self.assertEqual(queue, build_review_queue(sample, jev_by_id, second, cap=30, seed=3))
        self.assertNotEqual(queue, build_review_queue(sample, jev_by_id, second, cap=30, seed=4))

    def test_small_set_is_not_padded_and_order_is_not_grouped_by_task(self):
        sample, jev_by_id, second = disagreement_fixture()
        queue = build_review_queue(sample, jev_by_id, second, cap=100, seed=3)
        self.assertEqual(len(queue), 80)
        first_half = [q.split(":")[0] for q in queue[:40]]
        self.assertEqual(set(first_half), {"xsum", "wmt14"})


ITEMS = {
    "xsum:1": {"item_id": "xsum:1", "task": "xsum", "input_id": 1, "source": "SRC one",
               "reference": "REF one", "candidate": "CAND one",
               "p_task_valid": 0.9, "decision": "pass"},
    "wmt14:2": {"item_id": "wmt14:2", "task": "wmt14", "input_id": 2, "source": "SRC two",
                "reference": "REF two", "candidate": "CAND two"},
}


def run_review(answers, queue=("xsum:1", "wmt14:2"), out_path=None):
    printed, feed = [], iter(answers)

    def input_fn(prompt=""):
        printed.append(prompt)
        try:
            return next(feed)
        except StopIteration:
            raise EOFError

    review_disagreements.run(list(queue), ITEMS, out_path, input_fn, printed.append)
    return "\n".join(printed)


def read_verdicts(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "verdicts.jsonl"

    def test_review_cli_never_prints_judge_fields(self):
        out = run_review(["c", "q"], out_path=self.out)
        for leak in ("p_task_valid", "pass", "fail", "second", "stratum", "weight", "Jev", "0.9"):
            self.assertNotIn(leak, out)
        for shown in ("xsum", "SRC one", "REF one", "CAND one"):
            self.assertIn(shown, out)

    def test_review_resume_skips_done(self):
        run_review(["c", "q"], out_path=self.out)
        out = run_review(["e", "q"], out_path=self.out)
        self.assertNotIn("CAND one", out)
        self.assertIn("CAND two", out)
        rows = read_verdicts(self.out)
        self.assertEqual([r["item_id"] for r in rows], ["xsum:1", "wmt14:2"])
        self.assertEqual([r["verdict"] for r in rows], ["correct", "error"])
        for r in rows:
            self.assertEqual(set(r), {"item_id", "verdict", "note", "reviewed_utc"})

    def test_order_follows_queue_and_unknown_keys_rejected(self):
        out = run_review(["?", "?"], queue=("wmt14:2", "xsum:1"), out_path=self.out)
        self.assertLess(out.index("CAND two"), out.index("CAND one"))
        with self.assertRaises(ValueError):
            review_disagreements.run(["nope"], ITEMS, self.out, lambda p="": "q", lambda *a: None)

    def test_note_then_verdict_for_same_item_and_invalid_input_reprompts(self):
        out = run_review(["zzz", "n", "looks odd", "e", "q"], out_path=self.out)
        rows = read_verdicts(self.out)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verdict"], "error")
        self.assertEqual(rows[0]["note"], "looks odd")
        self.assertEqual(out.count("CAND one"), 1)  # same item not redisplayed in full

    def test_unterminated_last_line_tolerated(self):
        first = json.dumps({"item_id": "xsum:1", "verdict": "correct", "note": "", "reviewed_utc": "x"})
        self.out.write_text(first + '\n{"item_id": "wmt14', encoding="utf-8")
        run_review(["c"], out_path=self.out)
        rows = read_verdicts(self.out)
        self.assertEqual([r["item_id"] for r in rows], ["xsum:1", "wmt14:2"])
        # complete last record without newline is kept and a newline is added
        self.out.write_text(first, encoding="utf-8")
        run_review(["c"], out_path=self.out)
        self.assertEqual(len(read_verdicts(self.out)), 2)


class AuditCliTests(unittest.TestCase):
    """audit_sample.main against a temp root (judge_jev.ROOT patched for the --out guard)."""

    def setUp(self):
        import judge_jev
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.records, self.lexical = population()
        self.jev = self.root / "runs" / "p14-jev-pilot-t" / "records.jsonl"
        self.write(self.jev, self.records)
        self.proto = self.root / "proto.json"
        self.proto.write_text(json.dumps({"high": HIGH, "low": LOW}), encoding="utf-8")
        self.second = self.root / "runs" / "p14-second-audit-t" / "records.jsonl"
        self.out = self.root / "runs" / "p14-audit-t"
        saved = (judge_jev.ROOT, audit_sample.compute_lexical)
        judge_jev.ROOT = self.root
        audit_sample.compute_lexical = lambda *a, **k: dict(self.lexical)
        self.addCleanup(lambda: (setattr(judge_jev, "ROOT", saved[0]),
                                 setattr(audit_sample, "compute_lexical", saved[1])))

    @staticmethod
    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run_cli(self, *extra):
        import contextlib
        import io
        out, err = io.StringIO(), io.StringIO()
        argv = ["--out", "runs/p14-audit-t", "--seed", "1", "--jev-records", str(self.jev),
                "--second-records", str(self.second), "--protocol", str(self.proto), *extra]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = audit_sample.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_sample_refuses_overwrite_without_force_and_stores_sha(self):
        code, _, err = self.run_cli()
        self.assertEqual(code, 0, err)
        sample = (self.out / "sample.jsonl").read_text(encoding="utf-8")
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        import hashlib
        self.assertEqual(summary["jev_records_sha256"], hashlib.sha256(self.jev.read_bytes()).hexdigest())
        code, _, err = self.run_cli("--seed", "2")
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)
        self.assertEqual((self.out / "sample.jsonl").read_text(encoding="utf-8"), sample)
        code, _, err = self.run_cli("--seed", "2", "--force")
        self.assertEqual(code, 0, err)

    def test_sample_refuses_missing_expected_items_unless_allowed(self):
        self.write(self.jev, self.records[1:])
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("missing expected pilot items", err)
        self.assertIn("'xsum': 1", err)
        self.assertFalse((self.out / "sample.jsonl").exists())
        self.assertEqual(self.run_cli("--allow-missing")[0], 0)

    def second_records(self):
        rows = [json.loads(l) for l in (self.out / "sample.jsonl").read_text(encoding="utf-8").splitlines()]
        flip = {"pass": "fail", "fail": "pass"}
        recs = []
        for n, row in enumerate(rows):
            jev = "fail" if row["stratum"] == "fail" else "pass"
            recs.append({"item_id": row["item_id"], "task": row["task"], "error": None,
                         "decision": flip[jev] if n % 3 == 0 else jev})
        self.write(self.second, recs)

    def test_queue_stdout_is_blind_and_report_goes_to_file(self):
        self.assertEqual(self.run_cli()[0], 0)
        self.second_records()
        code, out, err = self.run_cli("--queue")
        self.assertEqual(code, 0, err)
        queue = json.loads((self.out / "queue.json").read_text(encoding="utf-8"))
        self.assertTrue(queue)
        printed = (out + err).lower()
        for word in ("low_lexical", "other_pass", "stratum", "strata", "pass", "fail", "uncertain",
                     "agree", "jev", "second", "weighted", "rate"):
            self.assertNotIn(word, printed)
        self.assertIn("xsum=", printed)
        self.assertIn("wmt14=", printed)
        report = json.loads((self.out / "queue-report.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(report["queued_per_task"].values()), len(queue))
        self.assertEqual(sum(c["count"] for c in report["queued_by_task_stratum_direction"]), len(queue))
        self.assertIn("weighted_rate", report["reweighted_disagreement"])

    def test_queue_refuses_when_jev_records_changed(self):
        self.assertEqual(self.run_cli()[0], 0)
        self.second_records()
        with self.jev.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.records[0]) + "\n")
        code, _, err = self.run_cli("--queue")
        self.assertEqual(code, 2)
        self.assertIn("changed since the sample was drawn", err)
        self.assertFalse((self.out / "queue.json").exists())
        (self.out / "summary.json").unlink()
        self.assertEqual(self.run_cli("--queue")[0], 2)


class CliGuardTests(unittest.TestCase):
    def test_out_must_be_under_p14(self):
        self.assertEqual(audit_sample.main(["--out", "runs/p13-x", "--seed", "1"]), 2)
        self.assertEqual(review_disagreements.main(["--queue", "q.json", "--out", "runs/p13-x/v.jsonl"]), 2)


if __name__ == "__main__":
    unittest.main()
