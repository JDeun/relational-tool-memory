"""Synthetic R8148 display reversal, tie and raw decision checks."""

import unittest

import numpy as np
from rtm_repair_memointentpair_raw import actions
from rtm_repair_memopairwrite_decide import decide
from test_repair_memopairwrite_decide import fixture


def _example(u=-1, r=4):
    args = fixture()
    logits, sim, choices, routers, scale, keys, train = args
    # The first request beats the second by 6+2U or 6 on the two
    # displays. Their difference removes the common offset.
    choices.fill(0)
    choices[0, 4, 0] = 6 + 2 * u
    choices[0, 6, 0] = 6
    routers[0, 0, 0] = r / 2
    logits[0, 4, 0, 6] = 1
    base = decide(*args)
    margin = np.zeros((2, 32, 4, 2, 2, 17))
    margin[..., :14] = base["directMargin"][0]
    signs = np.array([[1, -1], [-1, 1]])
    margin[0, 0, 1, :, :, 14:] = signs[..., None] * [u, r + 4 * u, r + 12 * u]
    selected = np.tile([0, 1], 512)
    if u or r:
        selected[4:8] = (signs * (u or r) < 0).reshape(-1)
    nine = np.zeros((1024, 9, 8))
    nine[:, :8] = logits[0]
    nine[6, 8, 6] = 2
    nine[:, 8, 7] = 99
    x = {
        "sim": sim[0],
        "scale": scale[0],
        "amountLogits": nine,
        "choices": choices[0],
        "slot_router": routers[0, 0],
        "single_router": routers[0, 1],
        "external_router": routers[0, 2],
        "selected": selected,
    }
    return x, keys, train, margin, base["amount"][0]


class IntentPairRaw(unittest.TestCase):
    def test_reversal_and_unchanged_base_actions(self):
        x, keys, train, margin, base = _example()
        result = actions(x, keys, train, margin)
        self.assertEqual(result.shape, (2, 32, 4, 2, 2, 26))
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result[..., :8], base[..., :8])
        np.testing.assert_array_equal(result[..., 9:23], base[..., 8:])
        np.testing.assert_array_equal(result[0, 0, 1, :, :, 8], [[6, 6], [7, 6]])
        # R+4U is zero. R resolves it in favor of the first underlying
        # service, while the other two margins select the other service.
        expected = np.array([[7, 6, 7], [6, 7, 6]])
        np.testing.assert_array_equal(result[0, 0, 1, :, :, 23:], [expected, expected])

    def test_both_tie_breakers_and_negative_router(self):
        for u, r, expected in (
            (0, 4, [6, 6, 6]),
            (0, -4, [7, 7, 7]),
            (-1, 12, [7, 6, 6]),
            (1, -12, [6, 7, 7]),
        ):
            with self.subTest(u=u, r=r):
                out = actions(*_example(u, r)[:4])
                np.testing.assert_array_equal(out[0, 0, 1, :, 0, 23:], [expected] * 2)
        # With both sources tied, selection follows the display, not
        # underlying service identity.
        out = actions(*_example(0, 0)[:4])
        np.testing.assert_array_equal(
            out[0, 0, 1, :, :, 23:],
            np.repeat(np.array([[[6], [7]], [[7], [6]]]), 3, axis=2),
        )

    def test_reject_modified_margins_and_selection(self):
        x, keys, train, margin, _ = _example()
        for index in (9, 13, 14, 15, 16):
            bad = margin.copy()
            bad[0, 0, 1, 1, 0, index] += 0.01
            with self.subTest(column=index), self.assertRaises(AssertionError):
                actions(x, keys, train, bad)
        # Both candidate quantities coincide here, so checking actions
        # alone could miss an inconsistent recorded selection.
        x["selected"][0] ^= 1
        with self.assertRaisesRegex(AssertionError, "selected"):
            actions(x, keys, train, margin)

    def test_invalid_ninth_logits_and_selection(self):
        x, keys, train, margin, _ = _example()
        with self.assertRaisesRegex(ValueError, "directMargin"):
            actions(x, keys, train, margin[..., :14])
        with self.assertRaisesRegex(ValueError, "selected"):
            actions({**x, "selected": x["selected"].astype(float)}, keys, train, margin)
        x["amountLogits"][0, 8, 6] = np.nan
        with self.assertRaisesRegex(ValueError, "amountLogits"):
            actions(x, keys, train, margin)
