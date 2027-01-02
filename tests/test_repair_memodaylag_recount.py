"""Scalar synthetic replay of all delayed-audit reader arms."""

import unittest

import numpy as np
from rtm_repair_memodaylag_recount import confirm


def fixture(i):
    rng = np.random.default_rng(43)
    small = (2, 1, 1, 8)
    full = (2, 128, 64, 8)
    prompt = rng.integers(256, size=small)
    prior = rng.integers(2, size=(*small, 2))
    current = rng.integers(2, size=(*small, 2))
    offers = (rng.integers(8, size=(*small, 1)) + [0, 3]) % 8
    dates = (rng.integers(8, size=(*small, 1)) + [0, 5]) % 8
    initial = rng.integers(2, size=small)
    receipt = np.take_along_axis(offers, initial[..., None], axis=-1)[..., 0]
    observed = np.full((7, *small), -1, dtype=np.int64)
    for arm in (0, 1, 2, 3, 4, 6):
        slot = (arm + 1) % 8
        observed[arm, ..., slot] = offers[..., slot, :].sum(-1) - receipt[..., slot]
    locked = {
        "text": rng.integers(-2, 3, size=(2, 256, 2)).astype(float),
        "hidden": rng.integers(-2, 3, size=(2, 2, 256, 2)).astype(float),
        "subject": rng.integers(2, size=256),
    }
    raw = {
        "score": rng.integers(-1, 2, size=(3, 256, 4)).astype(float),
        "direct": rng.integers(-1, 2, size=(3, 256, 4)).astype(float),
        "values": rng.normal(size=(3, 256, 8, 8)),
        "off": rng.normal(size=(256, 8)),
    }
    pred = np.empty((3, 13, *small), dtype=np.int64)
    for pos in np.ndindex(small):
        p = prompt[pos]
        for arm in range(13):
            reply = observed[(arm if arm < 7 else 0, *pos)]
            day = receipt[pos] if reply < 0 else reply
            bits = current[pos] ^ prior[pos] ^ int(day == offers[pos][1])
            code = 2 * bits[0] + bits[1]
            for seed in range(3):
                if arm < 7:
                    source = int(raw["score"][seed, p, code] < 0)
                    d = dates[pos][source]
                    result = np.argmax(raw["values"][seed, p, d])
                elif arm in (7, 8):
                    w = locked["text"][0, p] if arm == 7 else locked["hidden"][i, 1, p]
                    result = dates[pos][int(w @ (1 - 2 * bits) < 0)]
                elif arm in (9, 10):
                    feature = locked["subject"][p] if arm == 9 else 0
                    result = dates[pos][bits[feature]]
                elif arm == 11:
                    result = dates[pos][int(raw["direct"][seed, p, code] < 0)]
                else:
                    result = np.argmax(raw["off"][p])
                pred[(seed, arm, *pos)] = result

    public = {
        key: np.broadcast_to(x, (*full, *x.shape[4:]))
        for key, x in (
            ("prompt", prompt),
            ("prior", prior),
            ("current", current),
            ("offers", offers),
            ("dates", dates),
            ("receipt", receipt),
        )
    }
    return (
        public,
        np.broadcast_to(observed, (7, *full)),
        locked,
        raw,
        i,
        np.broadcast_to(pred, (3, 13, *full)),
    )


class LagRecountTest(unittest.TestCase):
    def test_scalar_reference(self):
        for model in (0, 1):
            confirm(*fixture(model))

    def test_one_changed_day_per_arm(self):
        *args, ref = fixture(1)
        pred = ref.copy()
        for arm in range(13):
            with self.subTest(arm=arm):
                pos = (2, arm, 1, 127, 63, 7)
                pred[pos] ^= 1
                with self.assertRaisesRegex(AssertionError, f"arm {arm}, seed 2"):
                    confirm(*args, pred)
                pred[pos] ^= 1

    def test_invalid_reply_and_panel(self):
        public, obs, *rest = fixture(0)
        with self.assertRaisesRegex(ValueError, "response panel"):
            confirm(public, obs[:6], *rest)
        with self.assertRaisesRegex(ValueError, "prediction panel"):
            confirm(public, obs, *rest[:-1], rest[-1][:2])
        invalid = obs.copy()
        invalid[0, 0, 0, 0, 0] = -2
        with self.assertRaisesRegex(ValueError, "outside prior offers"):
            confirm(public, invalid, *rest)
