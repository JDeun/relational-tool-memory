"""Panel transfer checks without requesting outcomes."""

import unittest

import numpy as np
import rtm_link_panel as t


class PanelChecks(unittest.TestCase):
    def test_limit(self):
        rng = np.random.default_rng(1190)
        logs = rng.normal(size=(4, 16))
        groups = []
        for l in logs:
            obs = np.vstack([l, l[t.swap.INDEX]])
            u, v = rng.random((2, 16))
            code = {"m": (rng.integers(0, 2, 16), 1 + rng.random((2, 12)))}
            p, row = t.scores(obs, u, v, 0.5, code, True)
            ref, old = t.audit.scores(obs, u, v, 0.5, code, True)
            np.testing.assert_array_equal(p, ref)
            for k in row:
                np.testing.assert_allclose(row[k][0], old[k][0], rtol=0, atol=1e-14)
                np.testing.assert_array_equal(row[k][1], old[k][1])
            groups.append((p, row))
        result, _ = t.allocate(groups, logs)
        before, _ = t.audit.allocate(groups)
        for name, x in result.items():
            np.testing.assert_allclose(x, before[name], rtol=0, atol=1e-14)

    def test_twin(self):
        z = np.arange(16.0).copy()
        z[2] = z[1]
        a = np.zeros((121, 16))
        a[:, 1] = 1
        fix = t.corrected(z, a)
        r = np.flatnonzero((t.I == 1) & (t.J == 4))[0]
        self.assertEqual(fix[r, 1], 1)
        self.assertEqual(fix[r, 4], 0)
        a[:, 1] = 0
        a[:, 4] = 1
        fix = t.corrected(z, a)
        self.assertEqual(fix[r, 1], 1)
        self.assertEqual(fix[r, 4], 1)

    def test_scoring_synthetic_only(self):
        import rtm_link_panel_score as s

        y = np.zeros((256, 64))

        def block(keys, impact):
            p = np.array([0.5, 0.5 - impact, 0.5 - impact / 4, 0.5 - 0.75 * impact])
            # A binary prediction with first moment equal to the second.
            a = np.broadcast_to(p[None, :, None, None, None], (32, 4, 2, 4, 16))
            return {
                "slots": np.arange(64).reshape(4, 16).tolist(),
                "duplicates": 0,
                "seed": 1,
                "moments": {k: a for k in keys},
            }

        direct = block(["no_bit"], 0.001)
        direct["moments"].update(block(["codebook_value"], 0.004)["moments"])
        extra = block([n + "_value" for n in s.seal.MODELS], 0.008)
        res = s.compare([direct] * 32, [extra] * 32, y)
        for n in ("codebook_value", *(m + "_value" for m in s.seal.MODELS)):
            self.assertAlmostEqual(res[n]["fraction"], 0.75)
            self.assertTrue(res[n]["efficiency"] and res[n]["adoption"])
