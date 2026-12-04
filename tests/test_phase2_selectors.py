import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase2_selectors as sel  # noqa: E402


def cand(input_id, rank, text, error=None):
    return {"candidate_id": f"t:test:{input_id}:candidate:{rank}", "example_id": f"t:test:{input_id}",
            "input_id": input_id, "candidate_rank": rank, "text": text, "generation_error": error}


def exact(a, b):
    return 1.0 if a == b else 0.0


GRID = "123456789|456789123|789123456|214365897|365897214|897214365|531642978|642978531|978531642"


class SelectorTests(unittest.TestCase):
    def test_majority_picks_most_frequent(self):
        pool = [cand(0, 0, "a"), cand(0, 1, "b"), cand(0, 2, "b"), cand(0, 3, "c")]
        row, share = sel.select_majority(pool, exact)
        self.assertEqual(row["text"], "b")
        self.assertEqual(row["candidate_rank"], 1)
        self.assertAlmostEqual(share, 0.5)

    def test_majority_tie_goes_to_mbr_then_rank(self):
        util = lambda a, b: 1.0 if {a, b} == {"a", "c"} else 0.0  # "a" is close to "c", "b" is not
        pool = [cand(0, 0, "b"), cand(0, 1, "a"), cand(0, 2, "c")]
        row, _ = sel.select_majority(pool, util)
        self.assertIn(row["text"], {"a", "c"})
        self.assertEqual(row["candidate_rank"], 1)  # a and c tie on MBR: lowest rank wins

    def test_mbr_counts_duplicates_but_unique_does_not(self):
        # x appears three times and agrees only with itself; y and z agree with each other.
        util = lambda a, b: 1.0 if a == b or {a, b} == {"y", "z"} else 0.0
        pool = [cand(0, 0, "x"), cand(0, 1, "x"), cand(0, 2, "x"), cand(0, 3, "y"), cand(0, 4, "z")]
        self.assertEqual(sel.select_mbr(pool, util)[0]["text"], "x")          # 2/4 vs 1/4
        self.assertEqual(sel.select_mbr_unique(pool, util)[0]["text"], "y")   # 1/2 vs 0/2, y before z

    def test_errors_never_selected_and_empty_pool(self):
        pool = [cand(0, 0, "bad", error="boom"), cand(0, 1, None), cand(0, 2, "ok")]
        for f in (sel.select_majority, sel.select_mbr, sel.select_mbr_unique):
            self.assertEqual(f(pool, exact)[0]["text"], "ok")
            self.assertIsNone(f([cand(0, 0, "bad", error="boom")], exact))

    def test_single_candidate(self):
        for f in (sel.select_majority, sel.select_mbr, sel.select_mbr_unique):
            self.assertEqual(f([cand(0, 0, "only")], exact)[0]["candidate_rank"], 0)

    def test_sudoku_utility(self):
        other = "2" + GRID[1:]
        self.assertEqual(sel.sudoku_utility(GRID, GRID), 1.0)
        self.assertAlmostEqual(sel.sudoku_utility(GRID, other), 80 / 81)
        self.assertEqual(sel.sudoku_utility(GRID, "12|34"), 0.0)

    def test_chrf_utility_matches_sacrebleu(self):
        from sacrebleu.metrics import CHRF
        u = sel.chrf_utility()
        self.assertAlmostEqual(u("a cat sat", "the cat sat"),
                               CHRF().sentence_score("a cat sat", ["the cat sat"]).score)

    def test_cached_utility(self):
        calls = []
        u = sel.CachedUtility(lambda a, b: calls.append((a, b)) or 0.5)
        u("a", "b"); u("a", "b"); u("b", "a")
        self.assertEqual(len(calls), 2)

    def test_run_pool_uses_first_k_by_rank(self):
        # ranks 0-3 say "a"; ranks 4-15 say "b": majority flips between K=4 and K=16
        cands = [cand(0, r, "a" if r < 4 else "b") for r in range(16)][::-1]
        rows = sel.run_pool(cands, exact, ks=(1, 4, 16))
        maj = {r["k"]: r for r in rows if r["selector"] == "S1_majority"}
        self.assertEqual(maj[1]["candidate_rank"], 0)
        self.assertEqual(maj[4]["candidate_rank"], 0)
        self.assertEqual(maj[16]["candidate_rank"], 4)
        self.assertEqual(len(rows), 3 * len(sel.SELECTORS))


class LeakGuardTests(unittest.TestCase):
    def _pool_dir(self, root, with_refs):
        d = Path(root)
        rows = [cand(i, r, GRID if (i + r) % 3 else GRID.replace("1", "x", 1)) for i in range(3) for r in range(4)]
        (d / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if with_refs:
            (d / "references.jsonl").write_text("this is not json {{{\n", encoding="utf-8")
        return d

    def test_output_identical_without_or_with_corrupt_references(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "a").mkdir()
            (Path(t) / "b").mkdir()
            a = self._pool_dir(Path(t) / "a", True)
            b = self._pool_dir(Path(t) / "b", False)
            for d in (a, b):
                sel.main(["--run-dir", str(d), "--task", "sudoku", "--out", str(d / "out"), "--ks", "1,4"])
            self.assertEqual((a / "out" / "selections.jsonl").read_bytes(),
                             (b / "out" / "selections.jsonl").read_bytes())
            spec = json.loads((a / "out" / "selection-spec.json").read_text(encoding="utf-8"))
            self.assertFalse(spec["reads_references"])
            self.assertEqual(spec["rows"], 3 * 2 * len(sel.SELECTORS))

    def test_source_never_names_references_file_outside_docstring(self):
        src = Path(sel.__file__).read_text(encoding="utf-8")
        code = src.split('"""', 2)[2]  # drop the module docstring
        self.assertNotIn("references.jsonl", code)
        self.assertNotIn("reference_id", code)


if __name__ == "__main__":
    unittest.main()
