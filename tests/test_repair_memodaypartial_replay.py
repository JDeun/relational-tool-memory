"""Synthetic replay checks with artificial routes and in-memory callbacks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypartial_replay as verify
from rtm_repair_memodaycausewrite_routes import classify
from rtm_repair_memodaytwincache_data import POLICIES, generate
from rtm_repair_memodaytwincache_measure import probe

eq = np.testing.assert_array_equal


def fixture(sample):
    orig = sample["cache"]
    mask = np.random.default_rng(964902).integers(2, size=(512, 32)).astype(bool)
    middle = np.where(mask[:, None, None, :], orig[:, 1], orig[:, 0])
    cache = np.stack((orig[:, 0], middle, orig[:, 1]), axis=1)
    shape = (512, 3, 2, 4, 5)
    rng = np.random.default_rng(964903)
    raw = {
        "cache": cache,
        "mask": mask,
        "build": np.asarray(1),
        "pages": np.asarray([2, 4096]),
        "ns": np.ones((*shape, 2), np.int64),
        "schedule": np.stack([rng.permutation(5) for _ in range(512 * 24)])
        .reshape(shape)
        .astype(np.int8),
        "prob": np.empty((*shape, 32)),
    }
    for k in ("site", "reply", "copy"):
        raw[k] = np.empty((*shape, 8), np.int8)
    for h, r, t, phase, arm in np.ndindex(512, 3, 2, 2, 5):
        idx = h, r, t, phase, arm
        table = cache[h, r, t] if phase else np.tile(sample["truth"][h, t], (2, 1))
        log, raw["prob"][idx] = probe(
            lambda copy, site, a=table: a[copy, site],
            sample["old"][h],
            sample["order"][h].tolist(),
            POLICIES[arm],
        )
        raw["site"][idx], raw["copy"][idx], raw["reply"][idx] = zip(*log, strict=True)
    for k in ("site", "reply", "copy", "prob"):
        raw[k][:, :, :, 2:] = raw[k][:, :, :, :2]
    return sample | raw


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route = np.arange(64, dtype=np.int32).reshape(32, 2)
        cls.sample = generate(cls.route, 193)
        cls.bank = fixture(cls.sample)

    def check(self, bank):
        with (
            patch.object(verify.history, "read", return_value={"route": self.route}),
            patch.object(verify, "generate", return_value=self.sample) as gen,
        ):
            result = verify.replay(bank)
            gen.assert_called_once_with(self.route, 964901)
            return result

    def test_choices(self):
        ticks, cause, prior, diverse, groups = self.check(self.bank)
        for field in (ticks, cause, prior, diverse, groups):
            self.assertEqual(field.shape, (512, 3, 2, 4, 32))
            self.assertEqual(field.dtype, np.bool_ if field is diverse else np.uint8)
            eq(field[..., :2, :], field[..., 2:, :])
        old = self.bank["old"][:, None, None, None, :]
        eq(prior, np.broadcast_to(old + 1, prior.shape))
        eq(ticks, 1 + old * np.sign(0.5 - self.bank["prob"][..., 4, :]))
        eq(cause, classify(groups))
        eq(diverse[:, 2], False)
        eq(diverse[..., ::2, :], False)
        self.assertTrue(diverse[:, 1, :, 1].any())
        eq((groups[:, 1] == 4) & self.bank["mask"][:, None, None, :], False)
        eq(diverse, np.broadcast_to((groups == 4).any(-1, keepdims=True), groups.shape))

    def test_damaged_inputs(self):
        for key in ("mask", "cache", "schedule", "ns", "prob", "reply"):
            damaged = self.bank[key].copy()
            if key == "mask":
                damaged[0, 0] ^= True
            elif key in ("prob", "reply"):
                # Preserve stale/rollback equality on a non-DP policy.
                damaged[0, 1, 0, 1::2, 0, 0] = 9
            else:
                damaged[0, 1].flat[0] = 0 if key == "ns" else 9
            with self.subTest(key=key), self.assertRaises((AssertionError, ValueError)):
                self.check(self.bank | {key: damaged})
