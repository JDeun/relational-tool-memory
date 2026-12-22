"""Synthetic R7661 tests with opposing position and numeric evidence."""

import unittest

import numpy as np
import rtm_repair_memonumeric_verify as audit
from test_repair_memoaux_verify import _fixture as aux_fixture


def _fixture():
    d, raw = aux_fixture()
    position = d["testPhi"]
    numeric = np.zeros_like(position)
    # A weaker, opposite signal on the left in the numerical domain.
    # On the right, every record must fall back to position.
    numeric[32:, 0, 0] = 0.5 * np.eye(2)[::-1]
    numeric[32:, 0, 1] = np.eye(2)
    for r in raw:
        r["signals"] = np.zeros((4, 1024, 2, 6))
    return {"oldPhi": position, "testPhi": np.concatenate([position, numeric], -1)}, raw


class MemoNumericVerify(unittest.TestCase):
    def test_domains_display_order_and_control_logits(self):
        d, raw = _fixture()
        vote, acc, brier = audit.decisions(d, raw)
        y = dict(audit.recount(vote), sideAccuracy=acc, brier=brier)
        np.testing.assert_array_equal(
            y["expected"],
            [[1, 0, 0.5, 0, 1, 1, 1, 1, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]
            * 2,
        )
        np.testing.assert_array_equal(y["domain"][:, :, 17], [[1, 0]] * 2)
        np.testing.assert_array_equal(y["groups"][:, :, 17], [[1] * 8 + [0] * 8] * 2)
        np.testing.assert_array_equal(y["language"][:, :, 17], 0.5)
        np.testing.assert_array_equal(vote[0, 0, 0, :, 17], [1, -1, -1, 1])
        np.testing.assert_array_equal(vote[1, 32, 0, :, 17], [-1, 1, 1, -1])
        np.testing.assert_array_equal(vote[0, 32, 1, :, 17], [1, -1, -1, 1])
        np.testing.assert_array_equal(acc, [[1, 0]] * 2)
        np.testing.assert_allclose(brier, [[1 / 16, 9 / 16]] * 2, rtol=0, atol=1e-15)
        z = {"vote": vote}
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, domain=y["domain"][:, ::-1]))
        vote[0, 32, 1, 0, 17] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, y)

    def test_numeric_cutoff_precedes_the_product_and_product_ties(self):
        d, raw = _fixture()
        numeric = d["testPhi"][..., 2:]
        numeric[32, 0, 0] = [[0, 1e-12], [1.1e-12, 0]]
        numeric[32, 1, 0] = [[0, 0], [0, 0.5]]
        numeric[32, 1, 1] = np.eye(2)
        # Left rule 0 uses +1 from position. Rule 1 uses the tiny +1.1e-12
        # numerical margin. Its product with -0.5 on the right is a tie.
        np.testing.assert_allclose(
            audit._numeric_first(d)[32],
            [1, -0.5, 1.1e-12, -0.55e-12],
            rtol=0,
            atol=1e-25,
        )
        vote, _, _ = audit.decisions(d, raw)
        np.testing.assert_array_equal(vote[0, 32, 0, :, 17], [1, -1, 1, 0])
        np.testing.assert_array_equal(vote[0, 32, 2, :, 17], [-1, 1, -1, 0])

    def test_full_feature_dot_does_not_renormalize(self):
        d, raw = _fixture()
        # An orthogonal unit channel would reduce the gap below tolerance
        # if the concatenated query were renormalized.
        for f in (d["oldPhi"], d["testPhi"]):
            f[0, 0, 0, 0, 0] = 1.1e-12
        d["testPhi"][0, 0, 1, 0, 2] = 1
        d["testPhi"][0, 0, 0, 0, 3] = 1
        vote, _, _ = audit.decisions(d, raw)
        np.testing.assert_array_equal(vote[0, 0, 0, :, 5], [1, -1, -1, 1])

    def test_independence_and_layout(self):
        d, raw = _fixture()
        raw[1]["signals"][1, 0, 0, 3] = 1
        with self.assertRaises(AssertionError):
            audit.decisions(d, raw)
        raw[1]["signals"] = raw[1]["signals"][..., :4]
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)
        d["testPhi"][0, 0, 0, 0, 0] = 3
        with self.assertRaises(AssertionError):
            audit.decisions(d, raw)
        with self.assertRaises(ValueError):
            audit.decisions(dict(d, testPhi=d["oldPhi"]), raw)


if __name__ == "__main__":
    unittest.main()
