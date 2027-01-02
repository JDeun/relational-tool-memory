"""Synthetic tests for source-shared clipping and accidental activation."""

import unittest

import numpy as np
import rtm_repair_memoclip_verify as verify


def fixture(factor=0.5):
    # Off favors the first option. The edit favors the first observed
    # rule, independently of what the second observation said.
    off = np.zeros((1024, 2), np.float32)
    off[::2, 0] = 1
    full = np.broadcast_to(off, (7, 3, 7, 2, 1024, 2)).copy()
    limited = np.broadcast_to(off, (7, 3, 2, 1024, 2)).copy()
    for w in range(2):
        sign = (1 - 2 * w) * np.array([1, -1, 0, 1, 1, -1, 1])
        full[:, :, 0, w, 1::2, 1] = 3 * sign[:, None, None]
        limited[:, :, w, 1::2, 1] = 3 * factor * sign[:, None, None]
    normal = np.array([0.005, 0.01 / factor, 0.01], np.float32)
    blocks = np.zeros((3, 3, 24, 2))
    blocks[..., 0] = np.array([0.04, 0.01, 0.004])[:, None, None]
    blocks[..., 1] = np.array([0.02, 0.01, 0.006])[:, None, None]
    kl = blocks.copy()
    kl[..., 0] *= -0.25
    ids = np.arange(24)
    altered = np.tile(ids, (3, 3, 1))
    altered[0, 1:, :6] += 1
    altered[1, :, 6] += 1
    altered[2, 2, 23] += 1
    return {
        "off": off,
        "logits": full,
        "clip": limited,
        "norm": np.broadcast_to(normal[None, :, None, None], (7, 3, 2, 1024)).copy(),
        "scale": np.full((7, 2, 1024), factor, np.float32),
        "stressNorm": np.tile(normal[:, None], (1, 24)),
        "stressScale": np.full(24, factor, np.float32),
        "stressNativeError": np.zeros(24),
        "tvBlocks": blocks,
        "klBlocks": kl,
        "baseIds": ids,
        "alteredIds": altered,
    }


class MemoClipVerify(unittest.TestCase):
    def test_signed_and_final_choices(self):
        d = {"styles": np.arange(32) % 16}
        raw = [fixture(), fixture(0.25)]
        paths = verify.decisions(d, raw)
        np.testing.assert_array_equal(paths[0, 0, 0, 1, 0, 0], [-1, -1, -1, -1])
        np.testing.assert_array_equal(paths[1, 0, 0, 1, 1, 2], [-1, -1, -1, 1])
        np.testing.assert_array_equal(paths[:, :, :, 0], 1)
        y = {
            "expected": np.array(
                [[[0.81, 0.81, 0.81, 0.81]] * 2, [[0.81, 0.81, 0.81, 0.5]] * 2]
            ),
            "tv": np.array([[0.06, 0.02, 0.01]] * 2),
            "kl": np.array([[0.01, 0.0075, 0.005]] * 2),
            "flips": np.array([[12, 3, 1]] * 2),
            "protected": np.array([True, False]),
        }
        verify.verify(d, raw, {"paths": paths}, y)
        with self.assertRaises(AssertionError):
            verify.verify(d, raw, {"paths": paths}, dict(y, protected=~y["protected"]))

    def test_distance_and_token_thresholds(self):
        paths = np.zeros((2, 32, 8, 2, 2, 3, 4), np.int8)
        raw = [fixture(), fixture()]
        raw[0]["alteredIds"][2, 0, 0] += 1
        raw[1]["tvBlocks"][1, 1, 3, 0] -= 0.001
        y = verify.recount(paths, raw)
        np.testing.assert_array_equal(y["expected"], 0.5)
        self.assertFalse(y["protected"].any())
        raw[0] = fixture()
        raw[1] = fixture()
        raw[1]["tvBlocks"][1:] *= 1.1
        np.testing.assert_array_equal(
            verify.recount(paths, raw)["protected"], [True, False]
        )

    def test_common_scale_and_replay(self):
        norms = np.array([[0, 0.005, 0.04], [0, 0.01, 0.01], [0, 0.004, 0.02]])
        verify._cap(norms, np.array([1, 1, 0.25]), norms.shape, 0)
        r = fixture()
        r["scale"][1, 0, 1] = 0.4
        with self.assertRaises(AssertionError):
            verify._paths(r)
        r = fixture()
        r["stressScale"][4] = 0.51
        with self.assertRaises(AssertionError):
            verify._stress(r)
        r = fixture()
        r["stressNativeError"][0] = 0.00301
        with self.assertRaises(ValueError):
            verify._stress(r)
        # The scale itself is close in absolute terms, but the resulting
        # edit violates the physical bound.
        with self.assertRaises(ValueError):
            verify._cap(np.full((3, 1), 2.0), np.array([0.0050001]), (3, 1), 0)

    def test_truth_and_vocabulary_guards(self):
        r = fixture()
        r["clip"][5, 0, 1, 1, 1] = -10
        with self.assertRaises(AssertionError):
            verify._paths(r)
        r["klBlocks"][0, 2, 3, 1] = np.nan
        with self.assertRaises(ValueError):
            verify._stress(r)
