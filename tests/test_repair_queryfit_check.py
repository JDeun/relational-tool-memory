"""Validate all query-dependent role writes against explicit vector sums."""

import unittest

import numpy as np
from rtm_repair_queryfit_check import read
from rtm_repair_reweigh_check import read as previous
from test_repair_livevalue_run import _fixture


class QueryFitCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7286)
        self.data, *_, self.slot, _ = _fixture()
        self.data["index"] = self.data["route"]
        self.data["historyIndex"] = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.data["receipt"] *= np.tile(rng.choice([-1, 1], (16, 2)), (1, 2)).ravel()
        self.hidden = rng.normal(size=(128, 2, 5, 8)).astype(np.float32)
        self.bank = rng.normal(size=(64, 3, 8)).astype(np.float32)
        self.axis = rng.normal(size=8)
        self.axis /= np.linalg.norm(self.axis)

    def replay(self):
        return read(self.data, self.hidden, self.bank, self.axis)

    def test_stage_mapping_and_late_write(self):
        result = self.replay()
        d, part, case, labels = previous(self.data, self.hidden)
        stages = [0, 1, 2, 3, 4] + [5, 6, 7, 8] * 4 + [13, 14]
        for k, a in (("labels", labels), ("drop", d), ("part", part)):
            np.testing.assert_allclose(result[k], a[stages], atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["case"], case[stages, ..., None])
        signed = d[stages, :, None] * [1, -1]
        expected = signed + (1 - abs(signed)) * case[stages]
        expected[0] = 0
        np.testing.assert_allclose(result["signal"], expected[..., None])
        for i in range(23):
            np.testing.assert_array_equal(
                result["receipt"][i, self.data["order"]], result["labels"][i, :, 0]
            )
        for k, a in result.items():
            np.testing.assert_array_equal(a[9], a[22])
            group = np.arange(64) // 8 if k == "receipt" else self.slot // 2
            np.testing.assert_array_equal(
                a[21], a[9 + (group == 2), np.arange(len(group))]
            )

    def test_mid_write_against_vector_sum(self):
        result = self.replay()
        for key in ("midDelta", "midDot", "evidence"):
            x = result[key]
            self.assertEqual(x.shape, (23, 128, 2, 1))
            self.assertFalse(x[:9].any())
        a = self.bank.astype(float)
        vectors = a[:, 1] - a[:, 2]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ids = self.data["order"]
        for i in range(9, 23):
            part = result["part"][i]
            weights = np.exp(3 * abs(part))
            if 13 <= i <= 16:
                weights = weights[..., ::-1]
            if 17 <= i <= 20:
                weights[:] = 1
            mass = weights * part / weights.sum(-1, keepdims=True)
            w = np.take_along_axis(mass, (ids % 2)[:, None], -1)
            v = (w[..., None] * vectors[ids][:, None] / 2).sum(-2)
            for key, expected in (
                ("midDelta", 0.08 * np.linalg.norm(v, axis=-1)),
                ("midDot", 0.08 * (v @ self.axis)),
                ("evidence", mass.sum(-1)),
            ):
                np.testing.assert_allclose(
                    result[key][i, ..., 0], expected, atol=1e-12, rtol=0
                )
        self.assertGreater(abs(result["midDot"][9] - result["midDot"][13]).max(), 1e-4)

    def test_cancelling_roles_and_hidden_targets(self):
        for start in range(0, 64, 4):
            self.bank[start + 2 : start + 4] = -self.bank[start : start + 2]
        result = self.replay()
        self.assertTrue(result["evidence"].any())
        self.assertFalse(result["midDelta"].any() or result["midDot"].any())
        self.data["index"] = np.column_stack([self.data["index"], np.arange(128)])
        self.bank[:, 0] += 5
        for k, x in self.replay().items():
            np.testing.assert_array_equal(x, result[k])

    def test_missing_or_invalid_roles(self):
        for bank, axis in (
            (self.bank[:63], self.axis),
            (self.bank * 0, self.axis),
            (self.bank, self.axis[:-1]),
            (self.bank, self.axis * 2),
            (self.bank, self.axis * np.nan),
        ):
            with self.assertRaises(ValueError):
                read(self.data, self.hidden, bank, axis)
