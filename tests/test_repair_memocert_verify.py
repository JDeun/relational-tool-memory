"""Synthetic confidence bins, restoration and matched-usage decisions."""

import unittest

import numpy as np
import rtm_repair_memocert_verify as audit


def _fixture():
    margin = np.zeros((2, 32, 2, 2, 2, 2, 2, 16))
    # Slip zero: weak and wrong. Slip one: strong and right.
    margin[..., 0] = [[-1, 1], [3, -3]]
    margin[..., 10] = margin[..., 0]
    margin[..., 12] = margin[..., 0]
    old = {"margin": margin, "paths": np.sign(margin).astype(np.int8)}
    x = {k: v.copy() for k, v in old.items()}
    follow = np.broadcast_to(np.eye(2, dtype=bool), (2, 32, 2, 2, 2)).copy()
    x["prob"] = np.where(follow, 0.8, 0.2)
    x["follow"] = follow
    x["use"] = follow.copy()
    x["copy"] = np.tile(np.array([1, -1], dtype=np.int8), (32, 1))
    _fixed(x)
    return old, x


def _fixed(x):
    x["paths"] = np.sign(x["margin"]).astype(np.int8)
    x["votes"] = np.where(
        x["use"][..., None, None, None],
        x["paths"],
        np.array([1, -1], dtype=np.int8)[:, None, None],
    )


class MemoCertVerify(unittest.TestCase):
    def test_prior_and_ties(self):
        old, x = _fixture()
        # History of slip requests should not affect any estimate.
        old["margin"][:, :, :, 0, 1] = 50
        old["paths"][:, :, :, 0, 1] = 1
        z = audit.decisions(old, x)
        np.testing.assert_array_equal(z["cut"], [[2, 0, 0]] * 2)
        np.testing.assert_allclose(
            z["rates"][0], [[0.25, 11 / 12], [0.55, 0.75], [0.55, 0.75]]
        )
        np.testing.assert_array_equal(z["use"][0, 0, 0, 0, 0, :, 0, 0], [0, 1])
        np.testing.assert_array_equal(z["use"][..., 0], z["use"][..., 4])

    def test_thinning_and_style_correction(self):
        old, x = _fixture()
        z = audit.decisions(old, x)
        y = audit.recount(x, z)
        np.testing.assert_array_equal(
            y["accuracy"], [[0.875, 0.75, 0.75, 0.875, 0.875]] * 2
        )
        np.testing.assert_array_equal(y["fixed"], 0.75)
        np.testing.assert_array_equal(y["random"], 0.75)
        np.testing.assert_array_equal(y["adjusted"], 8 / 65536)
        np.testing.assert_array_equal(y["valid"], True)
        np.testing.assert_array_equal(y["passed"], True)
        audit.verify(old, x, z, y)
        y["language"][0, 0, 0] -= 0.01
        with self.assertRaises(AssertionError):
            audit.verify(old, x, z, y)

    def test_corruption_and_restoration_fail_separately(self):
        old, x = _fixture()
        x["margin"][0, ..., 10] *= -1
        x["margin"][1, ..., 12] *= -1
        _fixed(x)
        z = audit.decisions(old, x)
        y = audit.recount(x, z)
        self.assertLess(y["accuracy"][0, 3], y["fixed"][0, 3])
        np.testing.assert_array_equal(y["valid"], False)
        np.testing.assert_array_equal(y["passed"], True)

    def test_per_language_and_reader_budget(self):
        old, x = _fixture()
        x["prob"][:, :, 1] = 0.5
        x["use"][:, :, 1] = False
        x["margin"][:, 0, ..., 0] = [[-1, 1], [-3, 3]]
        _fixed(x)
        z = audit.decisions(old, x)
        y = audit.recount(x, z)
        np.testing.assert_array_equal(y["language"][:, 1], 0.75)
        np.testing.assert_array_equal(y["passed"], False)
        # One item loses 1/4 over both request types in language zero. Only half
        # the eligible rows are chosen at random there and none in language one.
        np.testing.assert_array_equal(y["random"][:, 0], 0.75 - 0.25 / 32 / 2 / 2)

    def test_historical_and_current_inputs_are_separate(self):
        old, x = _fixture()
        z = audit.decisions(old, x)
        x["margin"] *= 10
        other = audit.decisions(old, x)
        for k in ("cut", "rates"):
            np.testing.assert_array_equal(z[k], other[k])
        old["margin"][1, 1, 1, 1, 1, 1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(old, x)


if __name__ == "__main__":
    unittest.main()
