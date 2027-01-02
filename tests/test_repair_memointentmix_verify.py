"""R7794. Synthetic controls for held-out fitting and tie accounting."""

import unittest

import numpy as np
import rtm_repair_memointentmix_verify as v


def _sample():
    rng = np.random.default_rng(7794)
    x = rng.normal(size=(2, 64, 2, 2, 11))
    x[0, :32] *= 14
    x[1, 32:] /= 4
    x[1, 32:, :, :, 4] = 0
    x[0, 0, 0] = 0
    x[0, 0, 0, :, 0] = (1e-12, -1e-12)
    x[1, 42, 0, :, 1] = (-1.01e-12, 1.01e-12)
    return {"margins": x}


def _oracle(x):
    a = x["margins"]
    margins = np.empty((*a.shape[:-1], 6))
    margins[..., 4:] = a[..., :2]
    correct = np.broadcast_to([1, -1], (32, 2, 2)).ravel()
    for m in range(2):
        halves = (slice(0, 32), slice(32, 64))
        for train, held in (halves, halves[::-1]):
            for j, cols in enumerate(
                (
                    (0, 3, 4, 5, 6, 7),
                    (1, 3, 4, 5, 6, 7),
                    (3, 4, 5, 6, 7),
                    (0, 1, 3, 4, 5, 6, 7),
                )
            ):
                block = np.take(a[m], cols, axis=-1)
                scale = np.sqrt(np.mean(block[train] ** 2, axis=(0, 1, 2)))
                block = np.tanh(block / np.where(scale == 0, 1, scale))
                design = block[train].reshape(128, -1)
                weight = np.linalg.solve(
                    design.T @ design + 4 * np.eye(len(cols)), design.T @ correct
                )
                margins[m, held, :, :, j] = block[held] @ weight
    vote = (margins > 1e-12).astype(np.int8) - (margins < -1e-12).astype(np.int8)
    score = (vote == np.array([1, -1])[:, None]) + 0.5 * (vote == 0)
    return {"margins": margins, "vote": vote}, {
        "overall": score.mean((1, 2, 3)),
        "language": score.mean((1, 3)),
        "groups": np.stack(
            [g.mean((1, 2, 3)) for g in np.split(score, 16, axis=1)], axis=1
        ),
        "domain": np.stack(
            [g.mean((1, 2, 3)) for g in np.split(score, 2, axis=1)], axis=1
        ),
    }


class IntentMixVerifyTest(unittest.TestCase):
    def test_cross_domain_oracle(self):
        x = _sample()
        z, y = _oracle(x)
        result = v.verify(x, z, y)
        self.assertEqual(result.keys(), y.keys())
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])
        np.testing.assert_array_equal(z["vote"][0, 0, 0, :, 4], [0, 0])
        np.testing.assert_array_equal(z["vote"][1, 42, 0, :, 5], [-1, 1])

    def test_no_held_out_influence_or_unused_columns(self):
        a = _sample()["margins"]
        initial = v._predict(a)
        a[..., [2, 8, 9, 10]] *= -1e6
        np.testing.assert_array_equal(v._predict(a), initial)
        a[0, 17, 1, 0] *= 1e6
        edited = v._predict(a)
        np.testing.assert_array_equal(edited[0, :17], initial[0, :17])
        np.testing.assert_array_equal(edited[0, 17, 1, 1], initial[0, 17, 1, 1])
        np.testing.assert_array_equal(edited[1], initial[1])
        self.assertGreater(np.linalg.norm(edited[0, 32:] - initial[0, 32:]), 0.01)

    def test_closed_form_single_channel(self):
        a = np.zeros((2, 64, 2, 2, 11))
        a[..., 0] = [1, -1]
        a[:, 32:, :, :, 0] *= -2
        pred = v._predict(a)
        weight = 128 * np.tanh(1) / (4 + 128 * np.tanh(1) ** 2)
        np.testing.assert_allclose(pred[:, :32, :, 0, 0], -weight * np.tanh(0.5))
        np.testing.assert_allclose(pred[:, 32:, :, 0, 0], -weight * np.tanh(2))
        np.testing.assert_allclose(pred[..., 1:3], 0, atol=1e-12)
        np.testing.assert_allclose(pred[..., 3], pred[..., 0], atol=1e-12)

    def test_reject_corrupted_fields(self):
        x = _sample()
        z, y = _oracle(x)
        for obj in (z, y):
            for key in obj:
                with self.subTest(key=key):
                    obj[key].flat[0] += 1
                    with self.assertRaises(AssertionError):
                        v.verify(x, z, y)
                    obj[key].flat[0] -= 1
        x["margins"].flat[0] = np.nan
        with self.assertRaises(ValueError):
            v.verify(x, z, y)
