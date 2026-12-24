"""Synthetic, label-free tests for the graded writer on the fresh panel."""

import unittest

import numpy as np
from rtm_repair_memodaycausewrite_legacy import check
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodaymixgain_fit import features
from rtm_repair_memodaymixgain_policy import infer, levels
from rtm_repair_memodayreflect_linear import predict
from test_repair_memodaywriter_audit import example as writer


def example(i=1):
    raw, train, reader = writer()
    bank = {
        "questions": np.resize(["Do cats sleep?", "Can tea cool?"], 64),
        "reports": np.tile(
            [
                "Cats run. Tea cools.",
                "Cats run. Tea boils.",
                "Dogs run. Tea boils.",
                "Dogs run. Tea cools.",
            ],
            (64, 1),
        ),
        "index": np.tile([[0, 1], [1, 2], [2, 3], [3, 0]], (64, 1, 1)),
    }
    rng = np.random.default_rng(9623)
    detector = {
        k.replace("avgZ", "plain"): v for k, v in reader.items() if k.startswith("avgZ")
    }
    params = {
        "loc": rng.normal(size=(2, 2, 5)),
        "sd": np.ones((2, 2, 5)),
        "w": rng.normal(size=(2, 2, 5)),
        "bias": rng.normal(size=(2, 2)),
    }
    x, z = [raw[k].astype(float) for k in ("x", "z")]
    plain = predict(np.abs(x[0] - x[1]), detector, "plain")
    fields = features(x, reader, plain, decisions(bank))
    prob = infer(np.stack([fields, fields]), params)[i]
    level = levels(prob[None].repeat(2, axis=0))[0].astype(np.int64)
    lang = np.arange(64) % 2
    sx = reader["avgX_sd"][lang, None]
    sz = reader["avgZ_sd"][lang, None]
    mx, mz = x.mean(0), z.mean(0)
    dx, dz = x[0] - mx, z[0] - mz
    ctx = (mx - reader["avgX_loc"][lang, None]) / sx
    v = []
    for j in range(3):
        gate = 2 / (1 + np.exp(-(ctx @ train["B"][j])))
        v.append((np.tanh((dx / sx) @ train["A"][j]) * gate) @ train["V"][j])
    s = np.array([-1, 0, 1])[:, None, None, None] * level.reshape(64, 4, 1)
    shift = s * (dx + v[0] * sx)
    moved = (mz + np.tanh(shift)).astype(np.float32)

    def project(state, name="avgZ"):
        return np.stack([predict(row, reader, name) for row in state])

    scores = np.stack(
        [
            project(moved),
            project(mx + s * (dx + v[1] * sx), "avgX"),
            project(mz + s * (dz + v[2] * sz)),
            project(mx + s * dx, "avgX"),
            project(mz + s * dz),
            project(mz + shift),
        ]
    )
    data = {
        "x": raw["x"],
        "z": raw["z"],
        "prob": prob,
        "level": level,
        "legacyMoved": moved,
        "legacy": scores.reshape(6, 3, 16, 16).astype(np.float32),
    }
    return data, bank, reader, detector, params, train, i


class LegacyAudit(unittest.TestCase):
    def test_both_models(self):
        for i in range(2):
            data = example(i)
            self.assertEqual(set(data[0]["level"].flat), {0, 1, 2})
            errors = check(*data)
            self.assertEqual(errors.shape, (6,))
            self.assertEqual(errors.dtype, np.float64)
            self.assertLess(errors.max(), 1e-5)
            data[5]["U"].fill(1e6)
            np.testing.assert_array_equal(errors, check(*data))

    def test_wrong_probability_or_level(self):
        for key in ("prob", "level"):
            args = example()
            a = args[0][key]
            a[0, 0] = 0 if a[0, 0] else 1
            with self.assertRaises(AssertionError):
                check(*args)

    def test_wrong_projection(self):
        for arm in range(6):
            args = example()
            args[0]["legacy"][arm, 2, 0, 1] += 0.001
            with self.assertRaises(AssertionError):
                check(*args)

    def test_small_wrong_sign(self):
        args = example()
        for key in ("avgZ_w", "avgZ_bias"):
            args[2][key] = args[2][key] * 1e-6
        args[0]["legacy"][[0, 2, 4, 5]] *= 1e-6
        check(*args)
        args[0]["legacy"][5, 2, 0, 1] *= -1
        with self.assertRaises(AssertionError):
            check(*args)

    def test_input_validation(self):
        args = example()
        args[0]["level"] = args[0]["level"].astype(float)
        with self.assertRaises(ValueError):
            check(*args)
        args = example()
        args[0]["prob"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            check(*args)
