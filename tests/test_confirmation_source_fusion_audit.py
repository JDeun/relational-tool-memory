"""Independent, synthetic FP64 writer catalogs. No backbone or study inputs."""

import json
import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_fusion_audit as audit


def fixture():
    rng = np.random.default_rng(3512)
    cases = list(product(range(4), range(2), range(2), range(2)))
    swap = [cases.index((k, a, 1 - r, c)) for k, a, r, c in cases]
    sham = [cases.index((k, 1 - a, r, c)) for k, a, r, c in cases]

    def channels():
        exp = rng.normal(size=(4, 2, 32))
        rel = rng.normal(size=(4, 2, 2, 32))
        return np.stack([exp[k, c] for k, a, r, c in cases]), np.stack(
            [rel[k, r, c] for k, a, r, c in cases]
        )

    def layouts(x, new):
        return np.stack([x, x, new, x[swap], x])

    e0, r0 = channels()
    e1, r1 = channels()
    e, r = layouts(e0, e1 + 2), layouts(r0, r1 - 1.5)
    original = 1 / (1 + np.exp(-r[..., 0]))
    center = np.stack([e0.mean(0), r0.mean(0)])
    scale = np.array(
        [np.linalg.norm(a - mu) / 32 for a, mu in zip((e0, r0), center, strict=True)]
    )
    x, y = (e - center[0]) / scale[0], (r - center[1]) / scale[1]
    params = rng.normal(0, 0.2, size=(5, 545))
    writes = np.empty((5, 5, 32, 8, 2))
    h = np.empty((5, 9, 32, 16))
    prob = np.empty((5, 9, 32))
    for j in range(9):
        row = params[j if j < 5 else 0]
        w, u = row[:512].reshape(2, 32, 8)
        exp = x @ w
        rel = (x if j == 4 else y) @ u
        if j == 6:
            rel.fill(0)
        elif j == 7:
            rel = rel[:, swap]
        elif j == 8:
            rel = rel[:, sham]
        z = np.tanh(np.stack((exp, rel), axis=-1)) * 0.15
        if j < 5:
            writes[:, j] = z
        a, b = z[..., 0] / 0.1, z[..., 1] / 0.1
        if j == 3:
            interaction = np.concatenate([a * b, (a + b) * np.sqrt(0.5)], axis=2)
        elif j == 5:
            interaction = np.zeros_like(h[:, j])
        else:
            interaction = np.concatenate([np.sin(a * b), a * a * b], axis=2)
        h[:, j] = interaction
        design = np.concatenate([z.reshape(5, 32, 16) / 0.1, interaction], axis=2)
        logits = design @ row[512:-1] + row[-1]
        prob[:, j] = 1 / (1 + np.exp(-logits))
    return {
        "cases": np.array(cases),
        "seeds": np.array([567400, 567401, 567402]),
        "arms": np.array(audit.ARMS),
        "layouts": np.array(audit.LAYOUTS),
        "s1_experience": e,
        "s1_relation": r,
        "s1_original": original,
        "s1_center": center,
        "s1_scale": scale,
        "s1_params": params,
        "s1_writes": writes,
        "s1_features": h,
        "s1_probabilities": prob,
        "s1_loss": rng.random((5, 96, 2)),
    }


class FusionAudit(unittest.TestCase):
    def setUp(self):
        self.v = fixture()

    def test_full_catalog_and_input_immutability(self):
        for a in self.v.values():
            a.flags.writeable = False
        d = audit.verify(self.v, 1)
        json.dumps(d, allow_nan=False)
        self.assertLess(d["maximum"], 1e-12)
        np.testing.assert_array_equal(d["lossEnd"], self.v["s1_loss"][:, -1, 0])
        np.testing.assert_array_equal(
            d["preclipMax"], self.v["s1_loss"][:, :, 1].max(1)
        )

    def test_tampered_risk_on_any_arm(self):
        for j in range(9):
            p = self.v["s1_probabilities"].copy()
            p[2, j, 31] += 1e-5
            with (
                self.subTest(arm=j),
                self.assertRaisesRegex(ValueError, "risk forecast"),
            ):
                audit.verify({**self.v, "s1_probabilities": p}, 1)

    def test_missing_ablations_and_mixed_projection(self):
        for j in (3, 5, 6, 7, 8):
            h = self.v["s1_features"].copy()
            h[2, j, 8, 4] += 0.03
            with self.subTest(arm=j), self.assertRaises(ValueError):
                audit.verify({**self.v, "s1_features": h}, 1)
        h = self.v["s1_features"].copy()
        h[:, 7] = h[:, 8]
        with self.assertRaisesRegex(ValueError, "transplanted interaction"):
            audit.verify({**self.v, "s1_features": h}, 1)

    def test_wrong_base_normalization_and_experience_only_control(self):
        avg = self.v["s1_experience"].mean((0, 1))
        mu = self.v["s1_center"].copy()
        mu[0] = avg
        with self.assertRaisesRegex(ValueError, "base means"):
            audit.verify({**self.v, "s1_center": mu}, 1)
        z = self.v["s1_writes"].copy()
        z[0, 4, :, :, 1] = z[0, 0, :, :, 1]
        with self.assertRaisesRegex(ValueError, "learned writes"):
            audit.verify({**self.v, "s1_writes": z}, 1)
        param = self.v["s1_params"].copy()
        param[0, -1] += 0.05
        with self.assertRaisesRegex(ValueError, "risk forecast"):
            audit.verify({**self.v, "s1_params": param}, 1)

    def test_metadata_trace_and_channel_guards(self):
        for key, value in (
            ("arms", self.v["arms"][::-1]),
            ("cases", self.v["cases"][::-1]),
            ("layouts", self.v["layouts"][::-1]),
            ("seeds", self.v["seeds"][::-1]),
            ("s1_loss", self.v["s1_loss"][:, 1:]),
            ("s1_loss", -self.v["s1_loss"]),
            ("s1_loss", self.v["s1_loss"] * np.nan),
            ("s1_params", self.v["s1_params"].astype(np.float32)),
            ("s1_scale", self.v["s1_scale"] * 2),
            ("s1_relation", self.v["s1_relation"] * np.nan),
            ("s1_original", self.v["s1_original"] + 1),
            ("s1_experience", self.v["s1_experience"][1:]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify({**self.v, key: value}, 1)


if __name__ == "__main__":
    unittest.main()
