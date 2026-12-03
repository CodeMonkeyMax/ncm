import pickle
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_phase1_dev import released_sudoku_examples
from prepare_phase1_test import BASELINE_RUNS

DATA = ROOT / ".local" / "artifacts" / "datasets" / "sudoku"


class ReleasedSudokuDevTests(unittest.TestCase):
    def test_refuses_test_overlap(self):
        with self.assertRaises(ValueError):
            released_sudoku_examples("sudoku-hard", 5, start=150)

    def test_new_levels_have_baseline_runs(self):
        self.assertEqual(BASELINE_RUNS["sudoku-medium"], "p16-sudoku-medium-greedy-n200-v1")
        self.assertEqual(BASELINE_RUNS["sudoku-hard"], "p16-sudoku-hard-greedy-n200-v1")

    @unittest.skipUnless((DATA / "hard" / "puzzles.pickle").exists(), "released data not downloaded")
    def test_released_rows_are_offset_disjoint_and_consistent(self):
        for task in ("sudoku-medium", "sudoku-hard"):
            inputs, references, spec = released_sudoku_examples(task, 50)
            level = task.split("-", 1)[1]
            puzzles = pickle.loads((DATA / level / "puzzles.pickle").read_bytes())
            self.assertEqual(spec["released_index_start"], 1000)
            self.assertEqual([row["input_id"] for row in inputs], list(range(50)))
            self.assertEqual(inputs[0]["source"], list(puzzles[1000]))
            test_sources = {tuple(p) for p in puzzles[:200]}
            self.assertFalse(test_sources & {tuple(row["source"]) for row in inputs})
            test_grids = {ref_text for ref_text in (
                "|".join("".join(str(d) for d in [t for t in sol if t != 10][r * 9:(r + 1) * 9])
                         for r in range(9))
                for sol in pickle.loads((DATA / level / "solutions.pickle").read_bytes())[:200])}
            self.assertFalse(test_grids & {ref["text"] for ref in references})
            for row, ref in zip(inputs, references):
                cells = [t for t in row["source"] if t not in (10, 11)]
                digits = [int(c) for c in ref["text"].replace("|", "")]
                self.assertTrue(all(c in (0, d) for c, d in zip(cells, digits)))
                self.assertEqual(ref["example_id"], f"{task}:validation:{row['input_id']}")


if __name__ == "__main__":
    unittest.main()
