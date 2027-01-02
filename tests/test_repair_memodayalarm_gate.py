"""Direct state path enumeration and intervention checks on synthetic orders."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodayalarm_gate import gates


def _panel(keep, informative, length):
    # Identical suppliers always offer day zero. The target is exceptional.
    # On informative rows, the first probe and the target share the same coin.
    n = len(keep)
    h = np.zeros((n, 8), dtype=np.int64)
    h[:, 4] = 1
    h[:, 0] = informative
    previous = np.roll(keep, 1)
    previous[::length] = -1
    return {
        "a": np.zeros((n, 4, 8), dtype=np.int64),
        "h": h,
        "item": np.full(n, 4),
        "probes": np.tile([0, 1], (n, 1)),
        "receipts": np.column_stack((h[:, 0] * keep, h[:, 1])),
        "previous": previous,
    }


def _exact(keep, informative, switch, rates):
    t = len(keep) - 1
    if not t:
        return 0.0
    totals = [0.0, 0.0]
    for path in product((0, 1), repeat=t + 1):
        p = 0.5
        for i, state in enumerate(path):
            if i:
                p *= switch if state != path[i - 1] else 1 - switch
            if i < t or informative:
                p *= rates[state] if keep[i] else 1 - rates[state]
        totals[path[-1] != path[-2]] += p
    return totals[1] / sum(totals)


class AlarmTest(unittest.TestCase):
    def test_paths_and_partial_stream(self):
        keep = [1, 1, 0, 0, 0, 1, 0, 1, 0]
        visible = [1, 0, 1, 0, 1, 0, 1, 1, 0]
        p = _panel(keep, visible, 5)
        for switch, low, high in (
            (1 / 32, 0.1, 0.9),
            (0.17, 0.05, 0.8),
            (0, 0.3, 0.95),
            (1, 0.7, 0.2),
        ):
            actual = gates(p, 5, switch, low, high)
            self.assertEqual(actual.dtype, np.float64)
            expected = [
                _exact(keep[(i // 5) * 5 : i + 1], seen, switch, (low, high))
                for i, seen in enumerate(visible)
            ]
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(gates(p, 5), gates(p, 5, 1 / 32, 0.1, 0.9))
        for n in range(len(keep) + 1):
            prefix = {k: v[:n] for k, v in p.items()}
            np.testing.assert_array_equal(gates(prefix, 5), gates(p, 5)[:n])

    def test_intervention_and_no_observation(self):
        keep = [1, 1, 1, 0, 1, 0, 1, 1]
        p = _panel(keep, [1, 0, 1, 1, 0, 0, 1, 1], 4)
        p["target"] = object()
        p["state"] = object()
        before = gates(p, 4)
        self.assertEqual(before[0], 0)
        self.assertAlmostEqual(before[1], 1 / 32)
        self.assertLess(before[2], 1 / 32)
        # Change an unprobed target's feedback only when it becomes available.
        p["previous"][2] = 0
        after = gates(p, 4)
        self.assertGreater(after[2], before[2])
        np.testing.assert_array_equal(before[:2], after[:2])
        np.testing.assert_array_equal(before[4:], after[4:])
        p["receipts"][3, 0] = 1
        updated = gates(p, 4)
        self.assertNotEqual(updated[3], after[3])
        np.testing.assert_array_equal(updated[:3], after[:3])
        np.testing.assert_array_equal(updated[4:], after[4:])
        np.testing.assert_allclose(gates(p, 4, 0.4, 0.7, 0.7), [0, 0.4, 0.4, 0.4] * 2)

    def test_invalid_or_contradictory(self):
        p = _panel([1, 0, 1], [1, 1, 1], 3)
        for kwargs in (
            {"length": 0},
            {"length": 3, "switch": np.nan},
            {"length": 3, "low": -0.2},
        ):
            with self.assertRaises(ValueError):
                gates(p, **kwargs)
        for key, idx, value in (
            ("previous", 0, 1),
            ("previous", 1, 0),
            ("receipts", (0, 1), 2),
            ("receipts", (2, 1), 2),
            ("item", 1, 0),
            ("probes", (2, 1), 0),
        ):
            failed = {k: v.copy() for k, v in p.items()}
            failed[key][idx] = value
            with self.assertRaises(ValueError):
                gates(failed, 3)


if __name__ == "__main__":
    unittest.main()
