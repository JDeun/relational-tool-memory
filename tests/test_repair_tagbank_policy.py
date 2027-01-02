import unittest

import numpy as np
import rtm_repair_tagbank_policy as p


class Controls(unittest.TestCase):
    def test_center_and_abstain(self):
        x = np.eye(5)[None, :, :]
        x[0, 4] = x[0, 0]
        y = np.array([[[1, 1, -1, -1]], [[-1, -1, 1, 1]], [[0, 0, 0, 0]]])
        np.testing.assert_allclose(p.projections(x, y), [[1], [-1], [0]])
        with self.assertRaises(ValueError):
            p.projections(x, np.ones_like(y))

    def test_readout(self):
        pos = np.tile(np.arange(4), (128, 1))
        v = np.array([0, 1, 0, 1])
        signs = p.src.STATES[:, v] * [1, 1, -1, -1]
        h = np.random.default_rng(7099).normal(size=(128, 2, 5, 17))
        means, individual = p.geometry(h, signs, pos, v)
        np.testing.assert_allclose(means[4:], individual[4:])
        np.testing.assert_allclose(individual[1], -individual[0])
        np.testing.assert_allclose(individual[4:].mean(0), individual[0])
        np.testing.assert_allclose(means, p.geometry(h[:, ::-1], signs, pos, v)[0])

    def test_two_pass(self):
        t = np.tile(np.arange(4), (128, 1))
        v = np.array([0, 1, 0, 1])
        labels = p.src.STATES[:, v] * [1, 1, -1, -1]
        a = {"logits": np.zeros((16, 128, 2, 2)), "hidden": np.ones((128, 2, 5, 8))}
        for key in ("ordinaryFirst", "ordinaryLast", "ordinaryError"):
            a[key] = np.zeros(24)
        a["logits"][1:7, :, 0, 0] = 1
        x, _, _, checks = p.decisions(
            a, np.full((6, 5, 128), -1.0), labels, t, v, np.zeros(128, int)
        )
        np.testing.assert_allclose(x[:, 10], 0)
        np.testing.assert_allclose(checks[:6], 0)
        self.assertEqual(x.shape, (6, 11, 128))
