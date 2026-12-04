import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ncm_trainer as T  # noqa: E402

PUZ = "000040008090000350040002100961000500800031400230000010050200080309056040000904005"
SOL = "713549268692817354548362197961428573875631429234795816456273981389156742127984635"


def _valid(g) -> bool:
    full = set(range(1, 10))
    rows = all(set(g[r].tolist()) == full for r in range(9))
    cols = all(set(g[:, c].tolist()) == full for c in range(9))
    boxes = all(set(g[r:r + 3, c:c + 3].reshape(-1).tolist()) == full for r in (0, 3, 6) for c in (0, 3, 6))
    return rows and cols and boxes


class AugmentTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.puz = torch.tensor([[int(c) for c in PUZ]] * 64).view(64, 9, 9)
        self.sol = torch.tensor([[int(c) for c in SOL]] * 64).view(64, 9, 9)

    def test_tokens_match_grid_tokens(self):
        self.assertEqual(T.grids_to_tokens(self.puz[:1], True)[0].tolist(), T.grid_tokens(PUZ, True))
        self.assertEqual(T.grids_to_tokens(self.sol[:1], False)[0].tolist(), T.grid_tokens(SOL, False))

    def test_augmented_pairs_stay_valid_and_consistent(self):
        g = self.torch.Generator().manual_seed(0)
        puz, sol = T.augment_grids(self.puz, self.sol, gen=g)
        for p, s in zip(puz, sol):
            self.assertTrue(_valid(s))
            clue = p != 0
            self.assertEqual(int(clue.sum()), 81 - PUZ.count("0"))
            self.assertTrue(bool((p[clue] == s[clue]).all()))

    def test_augmentation_varies(self):
        g = self.torch.Generator().manual_seed(1)
        _, sol = T.augment_grids(self.puz, self.sol, gen=g)
        self.assertGreater(len({tuple(s.reshape(-1).tolist()) for s in sol}), 60)


class GateTests(unittest.TestCase):
    def test_equal_models_pass(self):
        r = T.t0_gate([True, False] * 1000, [True, False] * 1000)
        self.assertTrue(r["pass"])
        self.assertEqual(r["diff_points"], 0.0)

    def test_much_worse_fails(self):
        ref = [True] * 1700 + [False] * 300
        ours = [True] * 1000 + [False] * 1000
        self.assertFalse(T.t0_gate(ours, ref, reps=500)["pass"])

    def test_two_points_worse_passes_three_fails(self):
        ref = [True] * 1700 + [False] * 300
        two = [False] * 40 + [True] * 1660 + [False] * 300   # -2.0 points
        four = [False] * 80 + [True] * 1620 + [False] * 300  # -4.0 points
        self.assertTrue(T.t0_gate(two, ref, reps=500)["pass"])
        self.assertFalse(T.t0_gate(four, ref, reps=500)["pass"])


class PowerWatchTests(unittest.TestCase):
    def test_trips_when_readings_fail(self):
        import subprocess
        from unittest import mock
        w = T.PowerWatch()
        w.max_read_failures = 3
        with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
            w._stop.wait = lambda s: None  # no real sleeping
            calls = {"n": 0}
            real_is_set = w._stop.is_set

            def stop_after_5():
                calls["n"] += 1
                return calls["n"] > 5 or real_is_set()
            w._stop.is_set = stop_after_5
            w._run()
        self.assertTrue(w.tripped)

    def test_nonfinite_exit_stops_chain(self):
        self.assertNotEqual(T.STOP_EXIT["nonfinite"], 0)


if __name__ == "__main__":
    unittest.main()
