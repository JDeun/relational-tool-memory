"""R8220 checks with shuffled families, known losses and changing direct winners."""

import unittest

import numpy as np
from rtm_repair_memosplit_check import check


def _fixture():
    rng = np.random.default_rng(81)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    omitted = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != omitted[..., None]
    per_family = np.zeros(34, int)
    per_family[:9] = [6, 4, 4, 2, 3, 6, 5, 5, 1]
    per_family[33] = 3
    wins = np.tile(member[:, None] < per_family, (2, 1, 1))
    # A rescue and a loss can coexist. Both models have the same net gain.
    wins[0, :, 7] = (member < 4) | (member == 6)
    wins[:, :, 9] = (group % 2 == 0) & (member < 5)
    wins[:, :, 32] = (group % 2 == 1) & (member < 5)
    wins[:, :, 10] = member == 6
    actions = np.broadcast_to(target[None, ..., None], (2, 128, 8, 34)).copy()
    for m, i in np.ndindex(2, 128):
        row = (omitted[m, i] + 1) % 8
        actions[m, i, row] ^= ~wins[m, i]
        if member[i] == 7:
            # Both lose this sentence, but on different decisions.
            actions[m, i, [row, (row + 1) % 8], 10] ^= 1

    counts = np.tile(16 * per_family, (2, 1))
    counts[:, [9, 10, 32]] = [40, 16, 40]
    delta = np.tile(np.array([16, 16, 48, 32, 32, 80, 56]) / 128, (2, 1))
    interval = np.repeat(delta[..., None], 2, axis=-1)
    samples = np.random.default_rng(821504).integers(8, size=(4096, 2, 8))
    odd = (samples % 2).sum(axis=(1, 2))
    best_direct = 5 * np.maximum(odd, 16 - odd)
    interval[:, -1] = np.quantile((96 - best_direct) / 128, (0.025, 0.975))
    score = {
        "counts": counts,
        "rows": counts + 768,
        "rescued": np.array([32, 16]),
        "lost": np.array([16, 0]),
        "disagreed": np.array([144, 144]),
        "fixedDirect": np.array([96, 96]),
        "harmedDirect": np.array([16, 16]),
        "delta": delta,
        "interval": interval,
        "improved": np.ones(2, bool),
        "repair": np.ones(2, bool),
        "internal": np.ones(2, bool),
    }
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool), score


class SplitCheckTest(unittest.TestCase):
    def test_rescues_and_losses_and_omitted_actions(self):
        args = _fixture()
        before = check(*args)
        self.assertEqual(set(before), set(args[-1]))
        self.assertTrue(before["improved"].all())
        self.assertGreater(before["lost"][0], 0)
        args[0][~args[2]] ^= 1
        check(*args)

    def test_eight_sentence_cutoff_and_language_pairing(self):
        args = _fixture()
        actions, _, _, group, _, _, score = args
        # The first model gains one per family in a single language. The
        # second loses one of those gains despite a positive lower bound.
        for model, n in enumerate((8, 7)):
            subset = group >= n
            actions[model, subset, :, 6] = actions[model, subset, :, 0]
            score["counts"][model, 6] = 96 - n
            score["rows"][model, 6] = 864 - n
            score["delta"][model, 0] = n / 128
            draw = np.random.default_rng(821504).integers(8, size=(4096, 2, 8))
            gains = (draw[:, 0] < n).sum(axis=1)
            score["interval"][model, 0] = np.percentile(gains / 128, [2.5, 97.5])
        score["improved"][1] = score["internal"][1] = False
        out = check(*args)
        self.assertTrue((out["interval"][:, 0, 0] > 0).all())

    def test_disabled_general_and_restoration(self):
        args = _fixture()
        args[4][0] = args[5][1] = False
        args[-1]["repair"][:] = args[-1]["internal"][:] = False
        self.assertTrue(check(*args)["improved"].all())

    def test_required_strict_ablations(self):
        args = _fixture()
        for j, arm in enumerate((3, 4)):
            args[0][j, ..., arm] = args[0][j, ..., 0]
            for name in ("counts", "rows"):
                args[-1][name][j, arm] = args[-1][name][j, 0]
        args[-1]["internal"][:] = False
        result = check(*args)
        self.assertTrue(result["repair"].all())

    def test_reject_wrong_claims_and_masks(self):
        args = _fixture()
        for name, value in args[-1].items():
            bad = value.copy()
            if bad.dtype.kind == "b":
                bad.flat[0] = not bad.flat[0]
            else:
                bad.flat[0] += 1
            with self.subTest(key=name), self.assertRaises(AssertionError):
                check(*args[:-1], {**args[-1], name: bad})
        args[2][0, 0] = True
        with self.assertRaises(ValueError):
            check(*args)
