"""Synthetic signed-state replay for the previous-order audit."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayepisode_recount as audit


def _toy(order):
    rng = np.random.default_rng(135)
    grid = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    now = np.stack([rng.permutation(grid) for _ in range(32)])
    swap = np.arange(32) % 2
    old = np.where(swap[:, None, None], now[..., ::-1], now)
    hid = {
        "status": (1 - now) // 2,
        "oldChannel": np.ones(32, dtype=int),
        "newChannel": 1 - swap,
    }
    past = rng.choice([-1, 1], (256, 32, 2))
    subject = order // 2 % 2
    polarity = np.where(order % 2, -1, 1)
    q = past[np.arange(256), :, subject] * polarity[:, None]
    history = past * q[..., None]
    archived = rng.integers(8, size=(256, 32))
    ep = {
        "histFlags": (1 - past) // 2,
        "histDates": np.stack((archived, (archived + 1) % 8), axis=-1),
        "histDay": (archived + (q < 0)) % 8,
        "dates": np.stack([rng.permutation(8)[:2] for _ in range(32)]),
    }
    raw = {
        "values": rng.normal(size=(3, 256, 8, 8)),
        "off": rng.normal(size=(256, 8)),
    }
    weights = rng.integers(-3, 4, size=(3, 3, 256, 2))
    for name, w in zip(("score", "direct", "previous"), weights, strict=True):
        raw[name] = w @ grid.T
    locked = {
        "text": rng.normal(size=(2, 256, 2)),
        "hidden": rng.normal(size=(2, 2, 256, 2)),
        "prediction": np.zeros((2, 3, 14, 256, 32, 4), dtype=np.int64),
    }
    corrected = now * history[:, :, None, :]
    writer = raw["values"].argmax(-1)

    def days(w, state=corrected, write=False):
        signed = (w[..., None, None, :] * state).sum(-1)
        day = np.where(signed >= 0, ep["dates"][:, 0, None], ep["dates"][:, 1, None])
        if not write:
            return day
        return writer[
            np.arange(3)[:, None, None, None], np.arange(256)[:, None, None], day
        ]

    pred = locked["prediction"][1]
    pred[:, 0] = days(weights[0], write=True)
    pred[:, 1] = days(weights[1])
    pred[:, 2:4] = days(locked["hidden"][1])
    pred[:, 4:6] = days(locked["text"])
    pred[:, 6] = raw["off"].argmax(-1)[:, None, None]
    pred[:, 7] = days(weights[0])
    pred[:, 8] = days(weights[0], old * history[:, :, None, :], write=True)
    pred[:, 9] = days(weights[2], now, write=True)
    pred[:, 10] = days(weights[0], -corrected, write=True)
    pred[:, 11] = pred[:, 0]
    pred[:, 12] = pred[:, 7]
    pred[:, 13] = days(np.eye(2)[subject])
    return (raw, locked, ep, hid, 1), np.argmax(
        (history[..., None, :] == grid).all(-1), axis=-1
    )


class TestEpisodeRecount(unittest.TestCase):
    def setUp(self):
        order = np.random.default_rng(345).permutation(256)
        stub = patch.object(audit.data, "permutation", return_value=order)
        stub.start()
        self.addCleanup(stub.stop)
        self.args, self.correction = _toy(order)

    def test_signed_replay(self):
        result = audit.restore(*self.args)
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, self.correction)

    def test_every_arm_checked(self):
        pred = self.args[1]["prediction"][1, 2, :, 253, 24, 3]
        for arm in range(14):
            with self.subTest(arm=arm):
                pred[arm] ^= 1
                with self.assertRaisesRegex(AssertionError, audit.data.ARMS[arm]):
                    audit.restore(*self.args)
                pred[arm] ^= 1

    def test_wrong_archived_outcome_even_if_other_candidate(self):
        ep = self.args[2]
        ep["histDay"][0, 15] = ep["histDates"][0, 15].sum() - ep["histDay"][0, 15]
        with self.assertRaisesRegex(AssertionError, "archived day"):
            audit.restore(*self.args)

    def test_ambiguous_archive(self):
        ep = self.args[2]
        ep["histDates"][0, 20] = ep["histDay"][0, 20]
        with self.assertRaises(ValueError):
            audit.restore(*self.args)
