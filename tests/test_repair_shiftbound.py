"""Synthetic transfer checks for the four-action ceiling."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_shiftbound_verify as verify

score, p = verify.score, verify.p


class ShiftBound(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7260)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = np.zeros((2, 4, 395, 128), np.int8)
        self.state = np.ones((17, 4, 2, 2, 2, 16), np.int8)
        self.mass = self.rng.dirichlet(np.ones(17), size=(5, 5))
        self.passed = np.ones(2, bool)

    def freeze(self):
        return p.freeze(self.index[:, :2], self.bank, self.state, self.mass)

    def evaluate(self):
        frozen = self.freeze()
        result = score.evaluate(**frozen, side=self.index[:, 2], passed=self.passed)
        replay = verify.audit(
            self.index, self.bank, self.state, self.mass, self.passed, frozen
        )
        for k, v in result.items():
            np.testing.assert_allclose(replay[k], v, atol=1e-12, rtol=0)
        return result

    def test_each_control_must_be_fixed_across_tickets(self):
        self.bank[:, :, 150] = self.truth
        self.bank[:, :, 152:] = -self.truth
        # Each of the first two direct controls covers one disjoint half.
        self.bank[:, 0, 152, :64] = self.truth[:64]
        self.bank[:, 0, 153, 64:] = self.truth[64:]
        self.bank[:, 1, 394] = self.truth
        self.passed[1] = False
        out = self.evaluate()
        self.assertEqual(out["bounds"].shape, (2, 2, 243))
        np.testing.assert_array_equal(out["previous"], 0)
        np.testing.assert_allclose(out["upper"], [[0.5, 0.5], [0, 0]])
        np.testing.assert_array_equal(out["argmin"], [[0, 0], [242, 242]])
        np.testing.assert_array_equal(out["below"], [[False, False], [True, False]])

    def test_original_gains_and_half_points(self):
        self.bank[:, :, 45] = self.truth
        self.bank[:, :, 46] = -self.truth
        for model, columns in enumerate(((86, 88), (95, 98))):
            self.bank[model, :, columns[0]] = self.truth
            self.bank[model, :, columns[1]] = -self.truth
        self.bank[1, 1, 95] = 0
        self.bank[0, 0, 150, :1] = self.truth[:1]
        self.bank[1, 0, 150, :3] = self.truth[:3]
        out = self.evaluate()
        np.testing.assert_allclose(out["previous"], [[0, 0], [0, 0.5]])
        np.testing.assert_allclose(out["upper"], [[1 / 256, 3 / 256], [0, 0.5]])
        np.testing.assert_array_equal(out["below"], [[True, False], [True, False]])

    def test_reports_random_bank_and_independent_probabilities(self):
        self.bank[:] = self.rng.integers(-1, 2, size=self.bank.shape)
        self.bank[:, :, 68] = self.bank[:, :, 13]
        self.state[:] = self.rng.integers(0, 4, size=self.state.shape)
        pins = {i: str(i) for i in (*p.SOURCES, 7257, 7258, 7259)}
        files = {
            7160: {"mass": np.stack((self.mass[:, ::-1], self.mass))},
            7231: {
                "stopState": np.stack(
                    (self.state * 0, self.state, self.state * 0), axis=-2
                )
            },
            7252: {"index": self.index},
            7255: {"bank": self.bank},
            7257: {"passed": self.passed},
        }

        def load(path, pin):
            self.assertIn(f"-{pin}-", path.name)
            return files[int(pin)]

        with (
            patch.dict(p.PINS, pins),
            patch.object(p.io, "load", load),
            patch.object(score, "LOCK", pins[7258]),
        ):
            for n, module in enumerate((p, score, verify), 7258):
                meta, files[n] = module.report()
                self.assertEqual(meta["run"], n)
                self.assertEqual(meta["registration"], p.REG)
            for key, x in files[7259].items():
                np.testing.assert_allclose(files[7260][key], x, atol=1e-12, rtol=0)
            files[7259]["bounds"][1, 1, 231] += 0.01
            with self.assertRaisesRegex(ValueError, "Changed bounds"):
                verify.report()

    def test_bad_freeze_or_replay(self):
        frozen = self.freeze()
        frozen["added"][0, 1, 5, 10] = 1
        with self.assertRaisesRegex(ValueError, "Changed added"):
            verify.audit(
                self.index, self.bank, self.state, self.mass, self.passed, frozen
            )
        self.bank[0, 0, 13, 0] = 1
        with self.assertRaises(ValueError):
            self.freeze()
        with (
            patch.dict(p.PINS, {7258: "different"}),
            self.assertRaisesRegex(ValueError, "Changed"),
        ):
            score.report()
