"""Hand-constructed score traces for the scalar tangent crossing replay."""

import unittest

import numpy as np
from rtm_repair_memodaydory_tangent_cross_check import verify


def example():
    base = np.zeros((5, 3, 2, 3))
    # At the exact cutoff both endpoints leave before all adjustments.
    base[:, 0] = [[0.25, -1, -1], [-0.25, 1, 1]]
    base[:, 1] = [[0.1, 0.125, -0.0625], [-0.05, 0.125, -0.0625]]
    gates = np.array([[-0.9, 0.9], [0.5, -0.5], [0.75, -0.75]])
    projection = np.zeros((3, 2, 2))
    projection[1] = [[0.25, -0.0625], [-0.5, 0.5]]
    coef = np.zeros(8)
    coef[-1] = 1
    bits = np.zeros((5, 5, 3, 2), dtype=bool)
    exits = np.full(bits.shape, 51, dtype=np.int8)
    bits[:, :, 0, 0] = True
    exits[:, :, 0] = 42
    # Row 1 has a negative vote. Inflating y still favors positive, and
    # inflating fit must instead amplify the negative projected score.
    bits[:, :, 1] = [[0, 0], [1, 0], [1, 1], [1, 1], [1, 0]]
    exits[:, :, 1] = [[51, 51], [46, 51], [46, 46], [46, 51], [46, 46]]
    # On all-zero scores only the signed vote can trigger an exit.
    exits[:, 1, 2] = 46
    bits[:, 1, 2, 0] = True
    return base, gates, projection, coef, bits, exits


class TangentCross(unittest.TestCase):
    def test_threshold_ties_and_independent_endpoints(self):
        self.assertTrue(verify(*example()))

    def test_path_scores_do_not_transfer(self):
        base, gates, projection, coef, bits, exits = example()
        gates[2] = 0
        for path in range(5):
            base[path, 2, 0, 1] = 0.25 if path % 2 else -0.25
            base[path, 2, 1, 2] = 0.01 if path == 2 else 0
            exits[path, :, 2] = [46, 51]
            bits[path, :, 2] = [bool(path % 2), path == 2]
        self.assertTrue(verify(base, gates, projection, coef, bits, exits))

    def test_all_eight_coordinates(self):
        base = np.zeros((5, 1, 2, 3))
        base[:, 0] = [[-0.125, 0.0625, -0.25], [0.0625, -0.125, 0.125]]
        gates = np.array([[0.5, -0.5]])
        projection = np.array([[[0.125, -0.5], [-0.0625, 0.25]]])
        # Four hand-computed rows, in endpoint and late layer order.
        matrix = (
            np.array(
                [
                    [16, 2, 1, -2, -1, 1, 1, 2],
                    [16, 2, 1, -2, -1, -4, 4, -8],
                    [-16, -1, -2, 1, 2, -2, -2, -1],
                    [-16, -1, -2, 1, 2, 2, -2, 4],
                ]
            )
            / 32
        )
        bits = np.zeros((5, 5, 1, 2), bool)
        exits = np.full(bits.shape, 51, np.int8)
        bits[:, :3, 0] = [[0, 1], [1, 0], [1, 0]]
        exits[:, 1:3, 0] = 46
        for coef in np.vstack((4 * np.eye(8), -3 * np.eye(8), np.arange(8))):
            fit = base[0, 0, :, 1:] + (matrix @ coef).reshape(2, 2)
            for rule, scores in enumerate((fit, fit + 0.2 * np.sign(fit)), start=3):
                stop = np.abs(scores[:, 0]) >= 0.25
                exits[:, rule, 0] = np.where(stop, 46, 51)
                bits[:, rule, 0] = np.where(stop, scores[:, 0], scores[:, 1]) > 0
            self.assertTrue(verify(base, gates, projection, coef, bits, exits))

    def test_mutations_and_validation(self):
        for j, index, value in (
            (0, (4, 2, 0, 0), 0.125),
            (0, (3, 1, 0, 1), -0.75),
            (1, (1, 1), 0.5),
            (2, (1, 1, 0), 0.5),
            (3, (7,), 0.0),
            (4, (2, 4, 1, 1), True),
            (5, (3, 2, 1, 1), 51),
            (5, (0, 0, 0, 0), 43),
        ):
            with self.subTest(array=j, index=index), self.assertRaises(ValueError):
                args = example()
                args[j][index] = value
                verify(*args)
        for j, a in enumerate(example()):
            for invalid in (a[:-1], a.astype(np.float32), a.tolist()):
                with self.subTest(array=j), self.assertRaises(ValueError):
                    args = list(example())
                    args[j] = invalid
                    verify(*args)
            if j < 4:
                with self.assertRaises(ValueError):
                    args = example()
                    args[j].flat[0] = np.nan
                    verify(*args)
