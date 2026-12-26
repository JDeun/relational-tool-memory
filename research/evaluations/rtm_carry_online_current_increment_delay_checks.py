"""R3104. Check causality, arrival boundary and decomposition for deferral."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_delay as study


class Delay(unittest.TestCase):
    def test_paths(self):
        steps = np.array([[2, 3, 4, 11, 16, 19, 31, 54], [1, 2, 3, 4, 5, 6, 7, 63]])
        stop = np.zeros((2, 9), int)
        stop[1] = 3
        choice = np.zeros_like(stop)
        flips = choice.copy()
        flips[:, 1] = 1
        flags = study.holds(*study.timeline(steps, stop, flips, choice))
        self.assertFalse(flags["all1"][0].any())
        np.testing.assert_array_equal(
            np.flatnonzero(flags["wrong2"][0, 1]), np.arange(4, 11)
        )
        self.assertFalse(flags["correct3"][0, 1].any())
        self.assertTrue(flags["correct3"][0, 0, 15])
        self.assertFalse(flags["correct3"][0, 0, 16])
        other = steps.copy()
        other[0, 3:] += 1
        different = study.holds(*study.timeline(other, stop, flips ^ 128, choice))
        for name in flags:
            np.testing.assert_array_equal(
                flags[name][..., :11], different[name][..., :11]
            )
        stop[1] = 6
        later = study.holds(*study.timeline(steps, stop, flips, choice))
        self.assertFalse(later["wrong1"][1, 1, -1])
        self.assertTrue(later["wrong2"][1, 1, -1])

    def test_reference(self):
        rng = np.random.default_rng(310401)
        steps = np.stack([np.sort(rng.choice(64, 8, replace=False)) for _ in range(6)])
        stop = rng.integers(0, 4, (6, 9))
        choice = rng.integers(0, stop + 1)
        flips = rng.integers(0, 256, (6, 9))
        flags = study.holds(*study.timeline(steps, stop, flips, choice))
        for h, p in np.ndindex(stop.shape):
            start = steps[h, stop[h, p]] + 2
            observed = 0
            for t in range(64):
                if t >= start and t in steps[h]:
                    observed += 1
                wrong = bool(flips[h, p] & (1 << choice[h, p]))
                for k in (1, 2, 3):
                    wait = t >= start and observed < k
                    for target, match in (
                        ("all", True),
                        ("wrong", wrong),
                        ("correct", not wrong),
                    ):
                        self.assertEqual(flags[f"{target}{k}"][h, p, t], match and wait)


if __name__ == "__main__":
    unittest.main()
