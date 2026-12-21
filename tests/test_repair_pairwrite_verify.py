"""Synthetic dual solves and priority labels for the paired-write SVD verifier."""

import unittest

import numpy as np
import rtm_repair_pairwrite_verify as audit


def contrast(feature):
    x = feature.astype(float)
    return (x[:, 0, 0] - x[:, 0, 1] - x[:, 1, 0] + x[:, 1, 1]) / 4


def margin(logits):
    return contrast(logits[..., 0].astype(float) - logits[..., 1])


def dual(rows, y):
    s = np.sqrt(np.mean(np.sum(rows * rows, axis=1)))
    x = rows / s
    return s, x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), y)


def model(rng, pairs, width):
    previous = {
        "gradient": rng.normal(size=(96, 2, 2, 2, width)).astype(np.float32),
        "coef": rng.normal(size=(2, width)),
        "scale": np.asarray(3.5),
    }
    run = {
        "gradient": rng.normal(size=(48, 2, 2, 2, width)).astype(np.float32),
        "base": rng.normal(size=(48, 2, 2, 2)).astype(np.float32),
        "signed": rng.normal(size=(48, 2, 2, 2, 2)).astype(np.float32),
        "ordinaryError": np.array([0.0, 1e-4, 0.002]),
    }
    old = contrast(previous["gradient"][48:]).reshape(48, -1)
    new = contrast(run["gradient"]).reshape(48, -1)
    d = (old[pairs[:, 0]] - old[pairs[:, 1]]) / 2
    s, b = dual(d, np.ones(24))
    offset = (old @ b / s).mean()
    run.update(scale=np.asarray(s), coef=b.reshape(2, width), offset=np.asarray(offset))
    y = np.zeros(48)
    y[pairs] = [1, -1]
    c = old.mean(0)
    scale, unpaired = dual(old - c, y)
    signed = margin(run["signed"])
    raw = (signed[:, 0] - signed[:, 1]) * np.linalg.norm(b) / (0.1 * s) - offset
    z = np.stack(
        (
            raw,
            new @ b / s - offset,
            ((new - c) / scale) @ unpaired,
            new @ previous["coef"].ravel() / previous["scale"],
            margin(run["base"]) / 2,
            np.zeros(48),
        )
    )
    return previous, run, 1 / (1 + np.exp(-2 * z))


def fixture(width=9):
    rng = np.random.default_rng(684901)
    train = rng.permutation(48).reshape(24, 2)
    rows = [model(rng, train, w) for w in (width, width + 3)]
    previous, runs, probability = zip(*rows, strict=True)
    p = np.stack(probability)
    pairs = rng.permutation(48).reshape(6, 2, 2, 2)
    truth = np.empty(48)
    truth[pairs] = [1, 0]
    hit = np.where(abs(p - 0.5) <= 1e-12, 0.5, (p > 0.5) == truth)
    brier = (p - truth) ** 2
    return (
        {"trainPairs": train},
        previous,
        runs,
        {"probability": p},
        {"pairs": pairs, "hit": hit, "brier": brier},
    )


class TestPairedWriteVerify(unittest.TestCase):
    def test_svd_and_dual_solutions(self):
        for width in (4, 55):
            data = fixture(width)
            result = audit.verify(*data)
            self.assertTrue(result["passed"])
            self.assertLess(result["maxError"], 1e-12)
            self.assertEqual(result["maxOrdinaryError"], 0.002)
            np.testing.assert_array_equal(data[-1]["hit"][:, 5], 0.5)
            np.testing.assert_array_equal(data[-1]["brier"][:, 5], 0.25)

    def test_only_previous_second_half_fits_the_direction(self):
        args = fixture()
        args[1][0]["gradient"][:48] *= -55
        self.assertTrue(audit.verify(*args)["passed"])
        args[1][0]["gradient"][48:] *= -1
        with self.assertRaises(ValueError):
            audit.verify(*args)

    def test_new_samples_do_not_change_training_or_other_queries(self):
        data, previous, runs, policy, _ = fixture()
        runs[0]["gradient"][1:] *= -77
        runs[0]["signed"][1:] *= -12
        probability, _, _ = audit.reconstruct(data["trainPairs"], previous[0], runs[0])
        np.testing.assert_allclose(
            probability[:, 0], policy["probability"][0, :, 0], rtol=0, atol=1e-12
        )
        self.assertGreater(abs(probability - policy["probability"][0]).max(), 1e-3)

    def test_reject_corrupted_fits_and_predictions(self):
        for k in (
            "scale",
            "coef",
            "offset",
            "ordinaryError",
            "probability",
            "hit",
            "brier",
        ):
            with self.subTest(k=k):
                args = fixture()
                if k in ("hit", "brier"):
                    value = args[-1][k]
                elif k == "probability":
                    value = args[3][k]
                else:
                    value = args[2][1][k]
                value.flat[0] += 0.01
                with self.assertRaises((ValueError, AssertionError)):
                    audit.verify(*args)

    def test_reject_duplicate_members_and_reversed_labels(self):
        for pos, k in ((0, "trainPairs"), (-1, "pairs")):
            args = fixture()
            arr = args[pos][k]
            arr.flat[0] = arr.flat[1]
            with self.assertRaises(ValueError):
                audit.verify(*args)
        args = fixture()
        args[-1]["pairs"] = args[-1]["pairs"][..., ::-1]
        with self.assertRaises((ValueError, AssertionError)):
            audit.verify(*args)

    def test_empty_bypass_or_singular_step(self):
        args = fixture()
        args[2][0]["ordinaryError"] = np.array([])
        with self.assertRaises(ValueError):
            audit.verify(*args)
        with self.assertRaises(ValueError):
            audit._fit(np.zeros((4, 3)), np.ones(4))
