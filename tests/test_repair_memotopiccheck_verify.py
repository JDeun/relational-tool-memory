"""Independent R8097 checks on invented services and constrained logits."""

import unittest
from math import comb

import numpy as np
from rtm_repair_memotopic_cases import build
from rtm_repair_memotopiccheck_metrics import evaluate
from rtm_repair_memotopiccheck_select import select
from rtm_repair_memotopiccheck_verify import _tail, verify
from test_repair_memotopic_cases import synthetic_pairs


def fixture():
    d = build(9025, pairs=synthetic_pairs())
    target = d["target"][256:, None, :]
    pred = np.broadcast_to(target, (2, 256, 8, 2)).copy()
    pred[:, 4:64:8, 0, 1] = 1  # Slot misses the first request for eight providers.
    pred[:, :, 1, 1] = 1  # Off misses both.
    pred[:, 7::8, 2, 1] = 1  # External misses only the second in reversed card order.
    lane = 2.0 * np.eye(2)[pred[..., 0]]
    # Only model zero's slot signal identifies all eight failures.
    lane[0, 6:64:8, 0] *= 0.1
    y = {
        "pred": pred,
        "laneLogits": lane,
        "amountLogits": 2.0 * np.eye(8)[pred[..., 1] - 1],
        "direct": np.broadcast_to(target, (2, 256, 9, 2)),
        "sim": np.zeros((2, 512, 2, 6)),
    }
    y["sim"][:, :, 0, :4] = 1.0
    y["sim"][:, :, 1, 4:] = 1.0
    h = {
        "margin": np.broadcast_to([3.0, -1.0, 2.0], (2, 256, 3)),
        "read": pred[:, :, [0, 2]],
        "action": np.broadcast_to(target, (2, 256, 3, 2)),
    }
    x = select(y, h)
    receipt = np.where(x["selected"], d["target"][260::8, 1][None, :, None] - 6, -1)
    z = dict(receipt=receipt, **evaluate(d, x, receipt))
    return d, y, h, x, z


class TestTopicCheckVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = fixture()

    def test_allocations_and_repair(self):
        z = verify(*self.inputs)
        x = self.inputs[3]
        np.testing.assert_array_equal(z["pass"], [True, False])
        np.testing.assert_array_equal(z["expectation"][:, :4], [[26, 8, 8, 32]] * 2)
        np.testing.assert_array_equal(z["full"][0, :, 0, :3].sum(0), [32, 8, 8])
        np.testing.assert_array_equal(z["partial"][0, :, 0, :3].sum(0), [32, 0, 0])
        self.assertAlmostEqual(z["p"][0], 1 / comb(32, 8))
        np.testing.assert_allclose(x["confidence"][0, 0, 2:], [1, 2, 3, 1 / 3])
        np.testing.assert_array_equal(
            np.flatnonzero(x["selected"][0, :, 0]), np.arange(8)
        )
        order = np.random.default_rng(809501).permutation(32)
        np.testing.assert_array_equal(
            np.flatnonzero(x["selected"][1, :, 0]), sorted(order[:8])
        )

    def test_tails(self):
        for failures in range(33):
            for hit in range(max(0, failures - 24), min(failures, 8) + 1):
                n = sum(
                    comb(failures, k) * comb(32 - failures, 8 - k)
                    for k in range(hit, 9)
                )
                self.assertEqual(_tail(failures, hit), n / comb(32, 8))

    def test_reject_changed_authoritative_fields(self):
        for stage in (3, 4):
            for name, original in self.inputs[stage].items():
                with self.subTest(name=name):
                    args = list(self.inputs)
                    forged = original.copy()
                    forged.flat[0] = (
                        not forged.flat[0]
                        if forged.dtype.kind == "b"
                        else forged.flat[0] + 1
                    )
                    args[stage] = {**args[stage], name: forged}
                    with self.assertRaises(AssertionError):
                        verify(*args)
