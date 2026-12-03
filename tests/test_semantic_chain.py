"""Seam test: the whole P1.4a chain on a temp root with fake clients only (no network).

Jev calibration -> second-judge calibration -> freeze -> Jev pilot -> second-judge uncertain
-> audit sample -> second-judge audit -> audit queue -> blind review -> analysis.
Each stage reads the previous stage's files through its real CLI, and every seam is checked
for non-empty, correct counts.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_semantic
import audit_sample
import calibrate_thresholds
import judge_jev
import judge_second
import review_disagreements
from analyze_semantic import build_pools
from semantic_protocol import JEV_MODEL, SECOND_MODEL, TASKS

# ---- fixture data ------------------------------------------------------------------

CALIB_KINDS = (("known_wrong", "negation_flip"), ("known_wrong", "entity_swap"),
               ("known_right", "identity"), ("known_right", "surface"))


def calibration_cases():
    cases = []
    for task in TASKS:
        for n in range(3):
            reference = f"The {task} council approved plan {n}."
            for kind, fault in CALIB_KINDS:
                candidate = {"negation_flip": f"The {task} council did not approve plan {n}.",
                             "entity_swap": f"The Leeds council approved plan {n}.",
                             "identity": reference,
                             "surface": reference[0].lower() + reference[1:-1]}[fault]
                cases.append({"item_id": f"{task}:calib:{n}:{kind}:{fault}", "task": task,
                              "input_id": n, "kind": kind, "fault_type": fault,
                              "instructions": "do the task", "source": f"source {n}",
                              "reference": reference, "candidate": candidate, "skip_reason": None})
    return cases


# Pilot: 2 inputs x 4 ranks per task. GOOD -> Jev pass, BAD -> Jev fail, MAYBE -> Jev uncertain.
# The second judge passes GOOD and MAYBE and fails BAD; FLIP inverts it (an audit disagreement).
PILOT_LAYOUT = {(0, 0): "GOOD", (0, 1): "BAD", (0, 2): "MAYBE", (0, 3): "GOOD FLIP",
                (1, 0): "MAYBE", (1, 1): "BAD FLIP", (1, 2): "GOOD", (1, 3): "BAD"}


def pilot_items():
    items = []
    for task in TASKS:
        for (i, r), label in PILOT_LAYOUT.items():
            items.append({"item_id": f"{task}:test:{i}:candidate:{r}", "task": task, "input_id": i,
                          "candidate_rank": r, "instructions": "do the task", "source": f"src {i}",
                          "reference": f"ref {i}", "candidate": f"{label} answer {i} {r}",
                          "skip_reason": None, "dedupe_key": f"{task}{i}{r}"})
    return items


def norm(text):
    return text.strip().rstrip(".").lower()


# ---- fake clients ------------------------------------------------------------------

class FakeJev:
    def __init__(self):
        self.calls = 0

    def system_one(self, *, state, questions, model=None):
        assert model == JEV_MODEL
        self.calls += 1
        cand = state["candidate"]
        if cand.startswith("MAYBE"):
            p = {"equivalent": 0.5, "task_valid": 0.5, "material_error": 0.5}
        elif cand.startswith("GOOD") or norm(cand) == norm(state["reference"]):
            p = {"equivalent": 0.95, "task_valid": 0.95, "material_error": 0.05}
        else:
            p = {"equivalent": 0.05, "task_valid": 0.05, "material_error": 0.95}
        return SimpleNamespace(model=JEV_MODEL, request_id=f"req{self.calls}",
                               usage=SimpleNamespace(input_tokens=50),
                               answers={q: SimpleNamespace(noul=p[q]) for q in questions})


def _between(text, tag):
    return text.split(f"<{tag}>\n", 1)[1].split(f"\n</{tag}>", 1)[0]


class FakeBatches:
    def __init__(self):
        self.created = []

    def create(self, *, requests):
        self.created.append(list(requests))
        return SimpleNamespace(id=f"batch_{len(self.created)}")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        out = []
        for req in self.created[int(batch_id.split("_")[1]) - 1]:
            prompt = req["params"]["messages"][0]["content"]
            cand, ref = _between(prompt, "candidate"), _between(prompt, "reference")
            good = cand.startswith(("GOOD", "MAYBE")) or norm(cand) == norm(ref)
            if "FLIP" in cand:
                good = not good
            answers = {"equivalent": {"answer": "yes" if good else "no", "reason": "r"},
                       "task_valid": {"answer": "yes" if good else "no", "reason": "r"},
                       "material_error": {"answer": "no" if good else "yes", "reason": "r"}}
            message = SimpleNamespace(
                content=[SimpleNamespace(type="text", text=json.dumps(answers))],
                stop_reason="end_turn", model=SECOND_MODEL,
                usage=SimpleNamespace(input_tokens=500, output_tokens=120))
            out.append(SimpleNamespace(custom_id=req["custom_id"],
                                       result=SimpleNamespace(type="succeeded", message=message)))
        return out


class FakeAnthropic:
    def __init__(self):
        self.messages = SimpleNamespace(batches=FakeBatches())


# ---- harness -----------------------------------------------------------------------

def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def call(fn, *args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fn(*args, **kwargs)
    return code, out.getvalue(), err.getvalue()


class SemanticChainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = root = Path(self._tmp.name)
        self.cases = calibration_cases()
        self.pilot = pilot_items()
        cases_path = root / "runs" / "p14-calibration-set-v2" / "cases.jsonl"
        write_jsonl(cases_path, self.cases)
        (cases_path.parent / "manifest.json").write_text(json.dumps({"seed": 7}), encoding="utf-8")
        self.lexical = {i["item_id"]: float(i["candidate_rank"]) for i in self.pilot}
        self.jev_client, self.second_client = FakeJev(), FakeAnthropic()
        self.protocol = root / "configs" / "phase1" / "semantic-protocol.json"

        def load(stage, tasks, ids_only=False):
            rows = self.cases if stage == "calibration" else self.pilot
            return [dict(r) for r in rows if r["task"] in tasks]

        pools = build_pools(self.pilot)
        patches = [
            (judge_jev, "ROOT", root), (judge_jev, "load_items", load),
            (judge_jev, "PROTOCOL_PATH", self.protocol),
            (judge_jev, "make_client", lambda: self.jev_client),
            (judge_second, "load_items", load),
            (judge_second, "make_client", lambda: self.second_client),
            (judge_second, "AUDIT_SAMPLE", root / "runs" / "p14-audit-v1" / "sample.jsonl"),
            (audit_sample, "compute_lexical", lambda *a, **k: dict(self.lexical)),
            (analyze_semantic, "load_pilot", lambda tasks=TASKS, input_ids=None: (pools, dict(self.lexical))),
            (analyze_semantic, "EXPECTED_INPUTS", (0, 1)),
            (analyze_semantic, "EXPECTED_CANDIDATES", 4),
            (analyze_semantic, "K_VALUES", (1, 4)),
        ]
        for module, name, value in patches:
            self.addCleanup(setattr, module, name, getattr(module, name))
            setattr(module, name, value)

    def runs(self, *parts):
        return self.root.joinpath("runs", *parts)

    def test_full_chain_with_fakes(self):
        n_cases, n_pilot = len(self.cases), len(self.pilot)

        # 1. Jev calibration
        code, out, err = call(judge_jev.main, ["--items", "calibration", "--task", "both", "--out",
                                               "runs/p14-jev-calibration-v1", "--cap-usd", "1"])
        self.assertEqual(code, 0, err)
        jev_cal = read_jsonl(self.runs("p14-jev-calibration-v1", "records.jsonl"))
        self.assertEqual(len(jev_cal), n_cases)
        self.assertTrue(all(r["error"] is None and r["judge_model_resolved"] == JEV_MODEL for r in jev_cal))
        self.assertEqual(self.jev_client.calls, n_cases)

        # 2. Second-judge calibration
        code, out, err = call(judge_second.main, ["--group", "calibration", "--out",
                                                  "runs/p14-second-calibration-v1", "--cap-usd", "5",
                                                  "--poll-seconds", "0"])
        self.assertEqual(code, 0, err)
        second_cal = read_jsonl(self.runs("p14-second-calibration-v1", "records.jsonl"))
        self.assertEqual(len(second_cal), n_cases)
        self.assertTrue(all(r["error"] is None for r in second_cal))
        wrong = sum(1 for c in self.cases if c["kind"] == "known_wrong")
        self.assertEqual(sum(r["decision"] == "fail" for r in second_cal), wrong)

        # 3. Freeze
        code, out, err = call(calibrate_thresholds.main, [], root=self.root)
        self.assertEqual(code, 0, err)
        protocol = json.loads(self.protocol.read_text(encoding="utf-8"))
        self.assertEqual((protocol["high"], protocol["low"]), (0.9, 0.1))
        self.assertFalse(protocol["incomplete_calibration"])
        self.assertEqual(protocol["gate_exclude"], [])
        for task in TASKS:
            self.assertEqual(protocol["counts"][task]["n_known_wrong"], wrong // 2)
            self.assertEqual(protocol["counts"][task]["n_false_pass"], 0)

        # 4. Jev pilot (gated by the freeze, which now passes)
        code, out, err = call(judge_jev.main, ["--items", "pilot", "--task", "both", "--out",
                                               "runs/p14-jev-pilot-v1", "--cap-usd", "1"])
        self.assertEqual(code, 0, err)
        self.assertNotIn("WARNING", err)
        jev_pilot = read_jsonl(self.runs("p14-jev-pilot-v1", "records.jsonl"))
        self.assertEqual(len(jev_pilot), n_pilot)

        # 5. Second judge on Jev-uncertain items
        jev_records = str(self.runs("p14-jev-pilot-v1", "records.jsonl"))
        code, out, err = call(judge_second.main, ["--group", "uncertain", "--out",
                                                  "runs/p14-second-uncertain-v1", "--cap-usd", "5",
                                                  "--poll-seconds", "0", "--jev-records", jev_records,
                                                  "--protocol", str(self.protocol)])
        self.assertEqual(code, 0, err)
        uncertain = read_jsonl(self.runs("p14-second-uncertain-v1", "records.jsonl"))
        maybes = sum(1 for i in self.pilot if i["candidate"].startswith("MAYBE"))
        self.assertEqual(len(uncertain), maybes)
        self.assertTrue(all(r["decision"] == "pass" for r in uncertain))

        # 6. Audit sample
        audit_args = ["--out", "runs/p14-audit-v1", "--jev-records", jev_records,
                      "--protocol", str(self.protocol),
                      "--second-records", str(self.runs("p14-second-audit-v1", "records.jsonl"))]
        code, out, err = call(audit_sample.main, audit_args)
        self.assertEqual(code, 0, err)
        sample = read_jsonl(self.runs("p14-audit-v1", "sample.jsonl"))
        confident = n_pilot - maybes
        self.assertEqual(len(sample), confident)  # small strata are taken whole

        # 7. Second judge on the audit sample
        code, out, err = call(judge_second.main, ["--group", "audit", "--out",
                                                  "runs/p14-second-audit-v1", "--cap-usd", "5",
                                                  "--poll-seconds", "0", "--protocol", str(self.protocol)])
        self.assertEqual(code, 0, err)
        audit = read_jsonl(self.runs("p14-second-audit-v1", "records.jsonl"))
        self.assertEqual(len(audit), confident)

        # 8. Review queue: only counts on stdout
        code, out, err = call(audit_sample.main, audit_args + ["--queue"])
        self.assertEqual(code, 0, err)
        queue = json.loads(self.runs("p14-audit-v1", "queue.json").read_text(encoding="utf-8"))
        flips = sum(1 for i in self.pilot if "FLIP" in i["candidate"])
        self.assertEqual(len(queue), flips)
        self.assertNotIn("pass", out + err)
        self.assertTrue(self.runs("p14-audit-v1", "queue-report.json").is_file())

        # 9. Blind review: the owner sides with the second judge on GOOD FLIP, with Jev on BAD FLIP
        by_id = {i["item_id"]: i for i in self.pilot}
        answers = iter("e" for _ in queue)  # GOOD FLIP has an error; BAD FLIP has an error
        shown = []
        written = review_disagreements.run(queue, by_id, self.runs("p14-review-v1", "verdicts.jsonl"),
                                           lambda prompt="": next(answers), shown.append)
        self.assertEqual(written, flips)
        self.assertNotIn("pass", "\n".join(shown))

        # 10. Analysis
        code, out, err = call(analyze_semantic.main, ["--bootstrap-samples", "20"], root=self.root)
        self.assertEqual(code, 0, err)
        result = json.loads(self.runs("p14-semantic-analysis-v1", "semantic-analysis.json")
                            .read_text(encoding="utf-8"))
        for task in TASKS:
            t = result["tasks"][task]
            self.assertEqual(t["jev_status_counts"], {"pass": 3, "fail": 3, "uncertain": 2,
                                                      "errored": 0, "skipped": 0, "missing": 0})
            self.assertEqual(t["second_uncertain_records"], 2)
            self.assertEqual(t["curves"]["1"]["jev_scored"]["mean"], 0.5)
            self.assertEqual(t["curves"]["1"]["judge_resolved"]["mean"], 1.0)
        rw = result["reweighted_disagreement"]
        self.assertEqual(rw["unweighted"], {"disagreements": flips, "confident": confident})
        ro = result["review_outcomes"]
        self.assertEqual((ro["queued"], ro["reviewed"]), (flips, flips))
        self.assertEqual(ro["agreed_with_counts"], {"jev": 2, "second": 2, "neither": 0})
        adj = ro["adjusted_confident_error"]["tasks"]
        for task in TASKS:
            for judge in ("jev", "second"):
                self.assertEqual((adj[task][judge]["n"], adj[task][judge]["n_against"]), (2, 1))
                self.assertAlmostEqual(adj[task][judge]["adjusted_confident_error"], 0.5 * (2 / 6))
        spend = result["spend"]["stages"]
        self.assertEqual(spend["p14-jev-calibration-v1"]["requests"], n_cases)
        self.assertEqual(spend["p14-jev-pilot-v1"]["requests"], n_pilot)
        self.assertEqual(spend["p14-second-audit-v1"]["requests"], confident)
        self.assertGreater(result["spend"]["per_judge"]["second"]["cost_usd"], 0)


if __name__ == "__main__":
    unittest.main()
