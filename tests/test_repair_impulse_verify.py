"""Synthetic tests of the independent gradient scale, SVD and policy audit."""

import unittest

import numpy as np
import rtm_repair_impulse_verify as audit


def diff(x):
    return (x[:, 0, 0] - x[:, 0, 1] - x[:, 1, 0] + x[:, 1, 1]) / 4


def one(rng, data, j, width):
    p = data["p"][j]
    groups = data["groups"]
    gradient = rng.normal(size=(96, 2, 2, 2, width)).astype(np.float32)
    base = rng.normal(size=(96, 2, 2, 2)).astype(np.float32)
    signed = rng.normal(size=(48, 2, 2, 2, 2)).astype(np.float32)
    design = diff(gradient.astype(float)).reshape(96, -1)
    s = np.sqrt(np.mean(np.sum(design[:48] ** 2, axis=1)))
    design /= s
    x = design[:48]
    rotated = p.copy()
    rotated[groups] = np.roll(p[groups], 1, axis=1)
    coef = x.T @ np.linalg.solve(
        x @ x.T + np.eye(48), 2 * np.stack([p, rotated], axis=1) - 1
    )
    f = diff(base[..., 0].astype(float) - base[..., 1])
    z = diff(signed[..., 0].astype(float) - signed[..., 1])
    raw = (z[:, 0] - z[:, 1]) * np.linalg.norm(coef[:, 0]) / (0.1 * s)
    primary = ((1 + raw) / 2).clip(0, 1)
    tangent, control = ((1 + design[48:] @ coef) / 2).clip(0, 1).T
    probability = np.stack(
        (
            primary,
            tangent,
            data["middle"][j],
            1 / (1 + np.exp(-f[48:])),
            np.full(48, 0.5),
            p[data["index"]].mean(1),
            control,
            data["contrast"][j],
            primary,
            primary,
            primary,
            primary,
        )
    )
    rec = {
        "gradient": gradient,
        "base": base,
        "signed": signed,
        "check": signed.reshape(-1, 2, 2)[:4].copy(),
        "scale": np.asarray(s),
        "coef": coef[:, 0].reshape(2, width),
        "rotated": coef[:, 1].reshape(2, width),
    }
    return rec, probability


def fixture(width=12):
    rng = np.random.default_rng(684001)
    groups = np.sort(rng.permutation(48).reshape(12, 4), axis=-1)
    h = rng.uniform(-0.45, 0.45, size=(48, 2, 2, 16, 2, 2))
    h[1, 1, 0, 4] = 0
    data = {
        "groups": groups,
        "index": groups[rng.permutation(48) // 4],
        "history": h,
        "p": rng.random((2, 48)),
        "middle": rng.random((2, 48)),
        "contrast": rng.random((2, 48)),
    }
    runs, prob = zip(*(one(rng, data, j, width) for j in range(2)), strict=True)
    refs = [v["base"].copy() for v in runs]
    prob = np.stack(prob)
    choice = np.empty((2, 12, 48, 2, 2, 16), np.int8)
    for arm in range(12):
        history = h.copy()
        if arm in (8, 9):
            history[..., 9 - arm] = 0
        if arm == 10:
            history[..., 0, :] *= -1
        x, y = np.moveaxis(history.sum(-1), -1, 0)
        r = prob[:, arm, :, None, None, None]
        score = r * x - (1 - r) * y
        choice[:, arm] = np.where(abs(score) > 1e-12, np.sign(score), 0)
    edge = rng.uniform(-1, 1, size=(48, 2, 16))
    path = 0.61375 + 0.21375 * edge[:, None] * choice
    return data, runs, refs, {"probability": prob, "choice": choice}, edge, path


class TestImpulseVerify(unittest.TestCase):
    def test_wide_and_narrow_dual_solutions(self):
        for width in (5, 63):
            result = audit.verify(*fixture(width))
            self.assertTrue(result["passed"])
            self.assertTrue(result["restored"].all())
            self.assertTrue((result["changed"] > 0).all())
            for name in ("maxFitError", "maxProbabilityError", "maxPathError"):
                self.assertLess(result[name], 1e-12)

    def test_no_query_leak_and_polarity(self):
        data, runs, refs, *_ = fixture()
        packet = runs[0]

        def run():
            return audit.fit(packet, data["p"][0], data["groups"], refs[0])

        prior = run()
        packet["gradient"][49:] *= -12.0
        packet["signed"][:] = packet["signed"][:, :, :, ::-1]
        now = run()
        np.testing.assert_allclose(
            now["internal"], -prior["internal"], atol=1e-12, rtol=0
        )
        self.assertEqual(prior["tangent"][0], now["tangent"][0])
        self.assertGreater(abs(prior["tangent"][1:] - now["tangent"][1:]).max(), 1e-3)

    def test_archive_and_restoration_logits(self):
        for which in ("reference", "check"):
            args = fixture()
            item = args[2][0] if which == "reference" else args[1][1]["check"]
            item.flat[0] += 0.001
            self.assertTrue(audit.verify(*args)["passed"])
            item.flat[0] += 0.002
            with self.assertRaises(ValueError):
                audit.verify(*args)

    def test_reject_forged_fit_choice_and_reward(self):
        for key in ("scale", "coef", "rotated", "probability", "choice", "path"):
            with self.subTest(key=key):
                args = fixture()
                if key == "path":
                    a = args[-1]
                elif key in ("probability", "choice"):
                    a = args[3][key]
                else:
                    a = args[1][0][key]
                a.flat[0] += 1 if key == "choice" else 0.01
                with self.assertRaises(AssertionError):
                    audit.verify(*args)

    def test_zero_design(self):
        args = fixture()
        args[1][0]["gradient"][:48].fill(0)
        with self.assertRaises(ValueError):
            audit.verify(*args)
