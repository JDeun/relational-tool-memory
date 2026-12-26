"""Synthetic protocol checks using unrelated seeds and handcrafted scores."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tangent as study
    import rtm_repair_memodaydory_tangent_fit as fit
    import rtm_repair_memodaydory_tangent_trial as trial


@unittest.skipIf(torch is None, "requires torch")
class ToyExperiment(unittest.TestCase):
    def test_pair_process(self):
        for rate, sign in ((0.0, -1), (1.0, 1)):
            h, y = fit.sample(9, 24, rate)
            self.assertTrue(torch.equal(y.prod(1), h[:, 1, 1] * sign))
            self.assertTrue(torch.equal(h[:, 0, 1], h[:, 1, 1]))
            self.assertTrue(torch.equal(h, fit.sample(9, 24, rate, observed=False)))
            q = fit.basis(8)
            torch.testing.assert_close(q.T @ q, torch.eye(8, dtype=h.dtype))
        with self.assertRaises(ValueError):
            fit.sample(1, 2, 1.01)

    def test_relation_tie_and_boundaries(self):
        h = torch.zeros((5, 2, 8), dtype=torch.float64)
        h[:, :, 0] = torch.tensor(
            [
                [0.125, 0.125],
                [0.125, -0.125],
                [0.125, 0.125],
                [0.25, 0.125],
                [0.125, 0.125],
            ]
        )
        h[:, :, 1] = torch.tensor([0.25, -0.25, -0.25, 0.25, 0.125])[:, None]
        h[:, :, 2] = (1 - h.square().sum(2)).sqrt()
        heads = torch.zeros((3, 9), dtype=h.dtype)
        heads[0, 0] = 1.0
        rel = torch.zeros(9, dtype=h.dtype)
        rel[1] = 1.0
        _, _, a = fit.evidence(h, heads, rel)
        torch.testing.assert_close(
            a,
            torch.tensor(
                [[0.25, 0.25], [0.25, -0.25], [0, 0], [0, 0], [0, 0]], dtype=h.dtype
            ),
        )

    def test_no_future_read(self):
        h, y = fit.sample(16, 20, 0.9)
        heads, relation = fit.learn(h, y)
        _, _, a = fit.evidence(h, heads, relation)
        a[:] = 1.0
        moved = fit.turn(h, heads, torch.arange(8, dtype=h.dtype), a)
        raw = fit.read(fit.states(h), heads)

        def features():
            return fit.direct_features(h, raw, moved, a, heads)

        prev = features()
        raw[:, :, 2] += 1
        self.assertTrue(torch.equal(prev[..., 0, :], features()[..., 0, :]))
        prev = features()
        raw[:, 1, 1:] -= 7
        self.assertTrue(torch.equal(prev[:, 0], features()[:, 0]))

    def test_smoke(self):
        h, y = fit.sample(27, 108, 0.93)
        heads, rel = fit.learn(h, y)
        # Force a confident relation and two weak readings in this fixture.
        heads[0] *= 0.08
        rel.zero_()
        rel[-1] = 0.78
        x, t = fit.sample(28, 58, 0.7)
        v, w, loss, keep = fit.fit_writer(x, t, heads, rel, steps=2)
        self.assertTrue(keep.any())
        self.assertEqual(tuple(loss.shape), (2, 2))
        params = {"heads": heads, "relation": rel, "vector": v, "coef": w}
        z, gold = fit.sample(29, 24, 0.7)
        raw = trial.forecast(z, params)
        raw["probe"] = trial.probe(x[:16], t[:16], params)
        report = study.panel(
            {k: v.numpy() for k, v in raw.items()}, params, gold.numpy() > 0
        )
        self.assertEqual(report["raw"]["plain"]["eligible"], 48)
        self.assertEqual(report["raw"]["inflate"]["changedSign46"], 0)
        self.assertLess(report["audit"]["signals"], 1e-9)
        altered = {k: v.numpy().copy() for k, v in raw.items()}
        altered["moved"][0, 0, 0] += 0.125
        with self.assertRaises(AssertionError):
            study.audit(altered, params)

    def test_recheck(self):
        x = np.arange(len(trial.ARMS) * 6).reshape(len(trial.ARMS), 1, 2, 3)
        active = np.arange(16) < 12
        np.testing.assert_equal(trial.recheck(x, active), x)
        active[1] = False
        np.testing.assert_equal(
            trial.recheck(x, active), np.broadcast_to(x[:1], x.shape)
        )
        with self.assertRaises(ValueError):
            trial.recheck(x, active[:12])

    def test_strict_criteria(self):
        def case():
            return {
                k: {"hits": 2 if k == "turn" else 1, "work": 3 if k == "turn" else 4}
                for k in trial.ARMS
            }

        cases = [
            [{"raw": case(), "checked": case()} for _ in range(3)] for _ in range(2)
        ]
        self.assertTrue(study.verdict(cases)["eligible"])
        cases[0][0]["raw"]["fit"]["hits"] = 2
        self.assertFalse(study.verdict(cases)["eligible"])
        cases[0][0]["raw"]["fit"]["hits"] = 1
        cases[0][0]["raw"]["plain"]["work"] = 3
        self.assertFalse(study.verdict(cases)["eligible"])
        cases[0][0]["raw"]["plain"]["work"] = 4
        cases[1][2]["checked"]["turn"]["hits"] = 0
        self.assertFalse(study.verdict(cases)["eligible"])

    def test_archive_tamper(self):
        x = {"f": np.zeros(2)}
        study.check_archive(x, x)
        with self.assertRaises(ValueError):
            study.check_archive(x, {"f": np.full(2, -0.0)})
