"""시뮬레이터가 한 판을 끝까지 돌리는지 확인."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import simulate  # noqa: E402


class SimulateTest(unittest.TestCase):
    def test_battles_finish_and_repeat_with_same_seed(self):
        for enemies in (1, 3):
            a = simulate.run_battle(seed=5, enemies=enemies, types=None, rolls=5, max_turns=60)
            b = simulate.run_battle(seed=5, enemies=enemies, types=None, rolls=5, max_turns=60)
            self.assertEqual(a, b)
            self.assertFalse(a["timeout"])
            self.assertGreaterEqual(a["turns"], 1)


if __name__ == "__main__":
    unittest.main()
