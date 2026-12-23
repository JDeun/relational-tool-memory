"""Synthetic paired holdouts and primal-reference temperature calibration."""

import unittest

import numpy as np
from rtm_repair_memostillscale_check import check


def fixture():
    rng = np.random.default_rng(635)
    index = rng.permutation(128)
    groups = index // 8
    labels = index % 8
    train = rng.normal(size=(128, 6)).astype(np.float32)
    train[:, 0] += labels / 4
    # A family-specific character repeats many times in both languages.
    # Counting it in a validation norm would materially depress similarities.
    clauses = [
        ("aaa", "bbb", "aba", "baa")[label % 4] + chr(0xAC00 + group % 8) * 8
        for group, label in zip(groups, labels, strict=True)
    ]
    return train, clauses, labels, groups


def reference(train, clauses, labels, groups):
    def unit(x):
        return (
            x
            / np.where(np.linalg.norm(x, axis=1) > 0, np.linalg.norm(x, axis=1), 1)[
                :, None
            ]
        )

    rows = unit(train.astype(float))
    features = [
        [s[i : i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1)]
        for s in clauses
    ]
    oof = np.empty((128, 3, 8))
    for f in range(8):
        test = np.isin(groups, [f, f + 8])
        hidden = unit(rows - rows[~test].mean(axis=0))
        keys = sorted({k for i in np.flatnonzero(~test) for k in features[i]})
        char = unit(
            np.asarray([[doc.count(k) for k in keys] for doc in features], float)
        )
        hybrid = np.column_stack((hidden, char)) / np.sqrt(2)
        for j, x in enumerate((hybrid, hidden, char)):
            w = np.linalg.solve(
                x[~test].T @ x[~test] + 0.1 * np.eye(x.shape[1]),
                x[~test].T @ np.eye(8)[labels[~test]],
            )
            oof[test, j] = x[test] @ w
    loss = np.empty((3, 64))
    for j in range(64):
        logits = oof * ((j + 1) / 2)
        logits -= logits.max(axis=2, keepdims=True)
        logprob = logits - np.log(np.exp(logits).sum(axis=2, keepdims=True))
        loss[:, j] = -logprob[np.arange(128), :, labels].mean(axis=0)
    return {"oof": oof, "loss": loss, "scale": (loss.argmin(1) + 1) / 2}


class TestStillScaleCheck(unittest.TestCase):
    def test_primal_and_fold_vocabulary(self):
        args = fixture()
        z = reference(*args)
        out = check(*args, z)
        self.assertEqual(set(out), {"oof", "loss", "scale"})
        self.assertEqual(out["loss"].shape, (3, 64))
        self.assertEqual(out["oof"].shape, (128, 3, 8))
        np.testing.assert_allclose(out["oof"], z["oof"], rtol=0, atol=1e-11)
        np.testing.assert_array_equal(out["scale"], z["scale"])

    def test_paired_holdout_isolation(self):
        train, text, labels, groups = fixture()
        before = check(
            train, text, labels, groups, reference(train, text, labels, groups)
        )
        other = np.flatnonzero(groups == (groups[0] ^ 8))
        train[other] *= -1
        labels[other] ^= 1
        for row in other:
            text[row] = "new held out words"
        after = check(
            train, text, labels, groups, reference(train, text, labels, groups)
        )
        np.testing.assert_array_equal(before["oof"][0], after["oof"][0])
        self.assertFalse(np.allclose(before["oof"], after["oof"]))

    def test_equal_losses_choose_first_grid_point(self):
        _, _, labels, groups = fixture()
        z = {
            "oof": np.zeros((128, 3, 8)),
            "loss": np.full((3, 64), np.log(8)),
            "scale": np.full(3, 0.5),
        }
        out = check(np.zeros((128, 4), np.float32), ["x"] * 128, labels, groups, z)
        np.testing.assert_array_equal(out["scale"], 0.5)
        z["scale"][1] = 1.0
        with self.assertRaises(AssertionError):
            check(np.zeros((128, 4), np.float32), ["x"] * 128, labels, groups, z)

    def test_altered_fit_or_malformed_inputs(self):
        args = fixture()
        z = reference(*args)
        for key, value in z.items():
            bad = value.copy()
            bad.flat[-1] += 0.5
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args, dict(z, **{key: bad}))
        for i, bad in (
            (0, args[0].astype(float)),
            (0, args[0] + np.nan),
            (1, args[1][1:]),
            (2, args[2] + 1),
            (3, args[3] % 8),
        ):
            trial = list(args)
            trial[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                check(*trial, z)
