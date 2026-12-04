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


if __name__ == "__main__":
    unittest.main()
