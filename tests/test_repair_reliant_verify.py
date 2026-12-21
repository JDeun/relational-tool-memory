import unittest

import numpy as np
from rtm_repair_reliant_score import evaluate
from rtm_repair_reliant_verify import verify_counts


class Counts(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(7113)
        index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        choice = rng.integers(-1, 2, (2, 32, 128))
        choice[1, 6:18] = choice[0, 6:18]
        damaged = rng.integers(-1, 2, (2, 6, 5, 128))
        damaged[:, 0] = choice[:, [5, 10, 11, 16, 17]]
        args = (choice, damaged, index, np.array([True, False]))
        result = evaluate(*args)
        self.assertFalse(verify_counts(*args, result).any())
        for key in result:
            bad = result[key].copy()
            bad.flat[0] = 1 if not bad.flat[0] else 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_counts(*args, {**result, key: bad})
