"""Synthetic crossed designs, using direct cell indexing as a bootstrap reference."""

import unittest

import numpy as np
from rtm_repair_memotimecross_check import check_action, check_gate


def panel():
    rng = np.random.default_rng(410)
    return np.divmod(rng.permutation(128) // 2, 8)


def reference(noun, verb, success, seed, controls):
    # Directly index each sampled grid rather than computing multiplicities.
    order = np.argsort(noun * 8 + verb)
    grid = success[order].reshape(8, 8, 2, 2, -1).sum(axis=(2, 3))
    draws = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    sampled = grid[draws[:, 0, :, None], draws[:, 1, None, :]].sum(axis=(1, 2))
    counts = np.vstack((grid.sum((0, 1)), sampled))
    gaps = (
        np.stack([counts[:, 0] - counts[:, j:k].max(1) for j, k in controls], axis=1)
        / 256
    )
    return gaps[0], np.quantile(gaps[1:], [0.025, 0.975], axis=0).T


def gate_fixture():
    noun, verb = panel()
    allow = np.zeros((128, 2, 2, 6), bool)
    allow[:, :, 1, 0] = True
    # Exactly twelve failed permits and twelve failed denials in disjoint rows.
    allow[:12, 0, 1, 0] = False
    allow[:12, 1, 0, 0] = True
    allow[:, :, 1, 1] = (noun != 0)[:, None]
    allow[:, :, 1, 2] = (verb < 7)[:, None]
    allow[:, :, 1, 3] = (noun < 4)[:, None]
    allow[:, :, 1, 4] = (verb < 4)[:, None]
    allow[:, :, 1, 5] = ((noun + verb) % 2 == 0)[:, None]
    top = np.zeros((128, 2, 2), int)
    top[0, :, 1] = 3
    kl = np.full((128, 2), 0.005)
    success = allow[:, :, 1] & ~allow[:, :, 0]
    delta, interval = reference(noun, verb, success, 831404, [(1, 2), (2, 3), (3, 6)])
    z = {
        "counts": np.array(
            [
                [244, 244, 232, 116],
                [224, 256, 224, 112],
                [224, 256, 224, 112],
                *([[128, 256, 128, 64]] * 3),
            ]
        ),
        "changes": 2,
        "meanKL": 0.005,
        "noRead": False,
        "transfer": True,
        "delta": delta,
        "interval": interval,
        "improved": False,
        "better": bool(interval[2, 0] > 0),
    }
    return allow, noun, verb, top, kl, z


def action_fixture():
    noun, verb = panel()
    target = (noun + verb) % 2
    allow = np.tile([False, True], (128, 2, 1))
    allow[:, 1, 0] = True
    allow[noun == 7, 0, 1] = False
    action = np.broadcast_to(target[:, None, None], (128, 2, 16)).astype(bool)
    action[:, :, 1:4] ^= True
    action[:, :, 4:15] ^= noun[:, None, None] != np.arange(11) % 8
    # Final control ties the primary method, preventing internal superiority.
    success = action == target[:, None, None]
    success[:, 1] = False
    success[noun == 7] = False
    delta, interval = reference(
        noun, verb, success, 832004, [(1, 2), (2, 3), (3, 4), (4, 15), (15, 16)]
    )
    z = {
        "joint": success.sum((0, 1)),
        "delta": delta,
        "interval": interval,
        "improved": True,
        "internal": False,
    }
    return allow, action, target, noun, verb, z


class TestTimeCrossCheck(unittest.TestCase):
    def test_gate_counts_and_independent_language_pair_draws(self):
        args = gate_fixture()
        verified = check_gate(*args)
        self.assertEqual(set(verified), set(args[-1]))
        self.assertTrue(verified["transfer"])
        self.assertFalse(verified["noRead"])
        self.assertFalse(verified["improved"])
        self.assertAlmostEqual(verified["delta"][0], 8 / 256)

    def test_transfer_thresholds_and_read_violations(self):
        allow, noun, verb, top, kl, z = gate_fixture()
        top[2, 0, 1] = 1
        check_gate(allow, noun, verb, top, kl, dict(z, changes=3, transfer=False))
        check_gate(
            allow,
            noun,
            verb,
            top * 0,
            kl * 3,
            dict(z, changes=0, meanKL=0.015, transfer=False),
        )
        allow[:12, 1, 0, 0] = False
        allow[:12, 1, 1, 0] = False
        z["counts"][0, :2] = [232, 256]
        check_gate(
            allow, noun, verb, top, kl, dict(z, changes=3, transfer=False, noRead=True)
        )

    def test_action_counts_both_decisions_and_reselects_best(self):
        args = action_fixture()
        result = check_action(*args)
        self.assertEqual(set(result), set(args[-1]))
        self.assertEqual(result["joint"][0], 112)
        self.assertEqual(result["delta"][3], (112 - 16) / 256)
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])

    def test_detect_altered_values(self):
        for fn, args in (
            (check_gate, gate_fixture()),
            (check_action, action_fixture()),
        ):
            for key in args[-1]:
                value = np.asarray(args[-1][key]).copy()
                if value.dtype.kind == "b":
                    value = ~value
                else:
                    value.flat[0] += 1
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    fn(*args[:-1], dict(args[-1], **{key: value}))

    def test_invalid_panel_and_binary_values(self):
        gate = gate_fixture()
        action = action_fixture()
        for fn, args, index, value in (
            (check_gate, gate, 1, np.zeros(128, int)),
            (check_gate, gate, 2, gate[2] + 1),
            (check_gate, gate, 3, gate[3] - 1),
            (check_gate, gate, 4, gate[4] * np.nan),
            (check_action, action, 0, action[0].astype(int)),
            (check_action, action, 1, action[1][:, :, :-1]),
            (check_action, action, 2, action[2] + 1),
        ):
            altered = list(args)
            altered[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                fn(*altered)
