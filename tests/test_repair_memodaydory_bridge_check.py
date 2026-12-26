"""Hand-built paired states and scalar bridge rules, without a model or labels."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_bridge_check import verify


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def toy(threshold=False):
    states = np.array(
        [
            [3, 4, 0],
            [0, 4, 0],
            [0, -4, 0],
            [-3, -4, 0],
            [1, 8, 0],
            [-1, 8, 0],
            [-1, -8, 1],
            [0, -6, 1],
        ],
        dtype=np.float32,
    )
    h = np.repeat(states[None], 8, axis=0)
    h[1, :2] = [[3, 0, 4], [0, 0, 4]]  # weak partner and no gate
    h[2, 2] = h[2, 3]  # both confident
    h[3, 4] = h[3, 5]  # zero polarity, despite a confident gate
    h[4, 6:] = 0
    h[5, 5] = 0
    h[6, 3, 0] = 3
    h[7, 4:] = [[0, 1, 1], [-0.1, 1, 1], [0.05, -1, 1], [0, -1, 1]]
    theta = np.array([1, 0, 0, 0], dtype=np.float32)
    w = np.array([0.1, 1.3, 0.025, -0.03, 0.02, 0.07, 0.03, -0.01], dtype=np.float32)
    if threshold:
        theta[:] = [0, 0, 0, -0.25]
        w[:] = 0
        w[-1] = 0.25
    data = {key: np.zeros((10, 8, 8), dtype=bool) for key in ("bits", "strong", "sent")}
    for name in ("orientation", "tail", "final"):
        data[name] = np.zeros((10, 8, 8), dtype=np.float32)
    for name in ("raw", "gate"):
        data[name] = np.zeros((10, 8, 4), dtype=np.float32)
    data["h42"] = np.repeat(h[None], 10, axis=0)
    data["delta"] = np.zeros_like(data["h42"])
    margins = np.array([0, 0.5, -1.0, 2.0, -0.1, 0.2, 0.1, 0.3], dtype=np.float32)
    data["tail"][:2] = data["final"][:2] = margins
    data["bits"][:2] = margins > 0
    for batch in range(8):
        for pair in range(4):
            left = pair * 2
            rows = slice(left, left + 2)
            a, b = h[batch, rows]
            x, y = np.linalg.norm(a), np.linalg.norm(b)
            gap = 4 * np.linalg.norm(a - b) / max(float(x + y), 1e-12)
            phi = np.array([*unit(a + b), *unit(abs(a - b)), gap, 1], dtype=np.float32)
            o = np.array(
                [unit(v) @ theta[:-1] + theta[-1] for v in (a, b)], dtype=np.float32
            )
            for arm in range(2, 10):
                key = arm, batch, rows
                r = 0 if arm == 7 else float(phi @ w)
                g = min(1, max(-1, r)) if abs(r) >= 0.25 else 0
                data["raw"][arm, batch, pair] = r
                data["gate"][arm, batch, pair] = g
                data["orientation"][key] = o
                for j in (0, 1):
                    index = arm, batch, left + j
                    if abs(o[j]) >= 0.25:
                        data["strong"][index] = True
                        data["bits"][index] = o[j] > 0
                    elif arm != 8 and g and abs(o[1 - j]) >= 0.25:
                        data["sent"][index] = True
                        data["bits"][index] = (o[1 - j] > 0) != (g > 0)
                    else:
                        data["tail"][index] = data["final"][index] = margins[left + j]
                if g and max(abs(o)) < 0.25:
                    s = 1 if g < 0 else -1
                    sign = np.sign(o[0] + s * o[1])
                    cap = 0.05 * min(x, y)
                    if arm in (2, 6):
                        first = (
                            (1 if arm == 2 else -1)
                            * sign
                            * cap
                            * abs(g)
                            * unit(theta[:-1])
                        )
                        data["delta"][key] = [first, s * first]
                    if arm == 9:
                        gap_vector = (a - b) * 0.5
                        first = (
                            g
                            * min(1, cap / max(np.linalg.norm(gap_vector), 1e-30))
                            * gap_vector
                        )
                        data["delta"][key] = [first, -first]
                    if arm == 4:
                        change = 0.4 * abs(g) * sign
                        data["final"][key] += [change, s * change]
                    if arm == 5:
                        u, v = margins[rows]
                        shift = g * (u - v) / 2
                        data["final"][key] += [shift, -shift]
                for j in (0, 1):
                    index = arm, batch, left + j
                    if not data["strong"][index] and not data["sent"][index]:
                        data["bits"][index] = data["final"][index] > 0
    return data, w, theta


class BridgeCheck(unittest.TestCase):
    def test_scalar_fixture(self):
        data, w, theta = toy()
        before = {name: value.copy() for name, value in data.items()}
        report = verify(data, w, theta)
        self.assertTrue(report["verified"])
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["remaining"][:2], [64, 64])
        self.assertEqual(report["remainingByBatch"][2][:3], [4, 5, 4])
        self.assertEqual(report["activePairs"][7], 0)
        self.assertTrue(report["writtenRows"][9])
        self.assertFalse(any(report["writtenRows"][3:6]))
        self.assertEqual(report["sent"][7:9], [0, 0])
        self.assertEqual(report["remaining"][7], report["remaining"][8])
        self.assertLess(report["remaining"][2], report["remaining"][8])
        for key, old in before.items():
            np.testing.assert_array_equal(data[key], old)

    def test_exact_threshold_and_no_tail(self):
        data, w, theta = toy(threshold=True)
        report = verify(data, w, theta)
        self.assertEqual(report["strong"][2:], [64] * 8)
        self.assertEqual(report["remaining"][2:], [0] * 8)
        self.assertTrue((data["gate"][2] == 0.25).all())
        data["gate"][2, 0, 0] = 0
        with self.assertRaises(ValueError):
            verify(data, w, theta)

    def test_perturbations(self):
        data, w, theta = toy()
        for field, index in (
            ("delta", (0, 0, 1, 0)),
            ("strong", (1, 0, 0)),
            ("orientation", (2, 2, 0)),
            ("raw", (3, 1, 3)),
            ("raw", (7, 0, 0)),
            ("gate", (6, 0, 2)),
            ("strong", (8, 1, 0)),
            ("sent", (2, 0, 1)),
            ("sent", (8, 0, 1)),
            ("bits", (1, 0, 0)),
            ("bits", (2, 0, 0)),
            ("bits", (3, 0, 1)),
            ("bits", (7, 0, 4)),
            ("delta", (2, 0, 0, 0)),
            ("delta", (2, 0, 4, 0)),
            ("delta", (6, 0, 7, 0)),
            ("delta", (9, 0, 6, 2)),
            ("delta", (3, 0, 5, 1)),
            ("tail", (2, 0, 1)),
            ("tail", (5, 0, 6)),
            ("final", (1, 0, 3)),
            ("final", (4, 0, 4)),
            ("final", (5, 0, 5)),
            ("final", (5, 1, 1)),
        ):
            old = data[field][index]
            data[field][index] = not old if data[field].dtype == bool else old + 0.1
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                verify(data, w, theta)
            data[field][index] = old
        data["h42"][3, 0, 0, 2] = -0.0
        with self.assertRaisesRegex(ValueError, "pre-write"):
            verify(data, w, theta)

    def test_invalid_inputs(self):
        data, w, theta = toy()
        for field, invalid in (
            ("bits", data["bits"].astype(int)),
            ("h42", data["h42"][0]),
            ("tail", data["tail"][:, :7]),
            ("delta", data["delta"] * np.nan),
            ("orientation", None),
        ):
            with self.assertRaises(ValueError):
                verify({**data, field: invalid}, w, theta)
        for rw, th in ((w[:-1], theta), (w.astype(float), theta), (w, theta * np.nan)):
            with self.assertRaises(ValueError):
                verify(data, rw, th)
