import json
import unittest
from fractions import Fraction

import rtm_repair_memodaydory_discus as z
import torch


class DiscusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        z.o.t.setup()
        cls.env = z.schedule(9373001, 1)[0]
        cls.stack = z.o.t.make(cls.env["net"])
        tags = torch.tensor([0, 0, 1, 2, 3, 5]).expand(3, -1)
        values = torch.tensor(
            [[-1, -1, 1, 1, 1, -1], [1, -1, -1, 1, 1, 1], [1, 1, 1, -1, 1, -1]],
            dtype=z.D,
        )
        cls.history = z.m.History(tags, values)
        cls.data = z.d.Inputs(
            torch.arange(24, dtype=z.D).reshape(3, 8).cos(),
            torch.tensor([1, 1, -1], dtype=z.D),
        )
        cls.x = torch.tensor([1] * 16 + [-1] * 64 + [1] * 48)

    def test_nested_calibration(self):
        self.assertEqual(self.env["calibration"]["0"], 9373081)
        self.assertEqual(self.env["calibration"]["3/4"], 9373084)
        rates = z.priors(self.x, 3)
        self.assertEqual(rates["small"], 0)
        self.assertEqual(z.estimate(-self.x[:16]), 1)
        self.assertEqual(rates["native"], Fraction(1, 2))
        self.assertEqual(rates["oracle"], Fraction(3, 4))
        self.assertEqual(z.estimate(torch.tensor([1] * 5 + [-1] * 3)), Fraction(5, 18))

    def test_conditional_mean(self):
        state = z.p.scan(self.history)
        lik = z.evidence(state)
        self.assertTrue(torch.equal(lik, z.evidence(None, self.history.reverse())))
        self.assertTrue(
            z.f.equal(z.posterior(lik, z.FIXED), z.p.posterior(self.history))
        )
        for q in (0, 1):
            # Under a known transition, map past reports into current coordinates.
            transformed = self.history.value.clone()
            transformed[:, :3] *= 1 - 2 * q
            expected = []
            for row in transformed.tolist():
                weights = []
                for now in (1, -1):
                    w = 1
                    for device, prior in enumerate(((5, 11), (1, 15))):
                        subtotal = 0
                        for switch, mass in zip((-1, 1), prior, strict=True):
                            for k, v in zip(z.p.COMMANDS, row, strict=True):
                                if k % 2 == device and v == switch * (
                                    1 if k == 5 else now
                                ):
                                    mass *= 7
                            subtotal += mass
                        w *= subtotal
                    weights.append(w)
                expected.append((weights[0] - weights[1]) / sum(weights))
            self.assertTrue(
                z.f.equal(
                    z.posterior(lik, Fraction(q)), torch.tensor(expected, dtype=z.D)
                )
            )

    def test_disconnected_tools_can_share_information_about_devices(self):
        first = z.evidence(z.p.scan(self.history))
        edited = z.evidence(z.p.scan(self.history.edit()))
        self.assertNotEqual(
            float(z.posterior(first, Fraction(1, 2))[0]),
            float(z.posterior(edited, Fraction(1, 2))[0]),
        )

    def test_independent_heads(self):
        params = z.initialize(self.env)
        self.assertEqual(set(params), {"native", "uv", "input"})
        y = self.data.report
        feats = z.Features(
            z.d.route(self.stack, self.data).h1,
            self.data.x,
            y * z.p.posterior(self.history),
        )
        logits = z.scores(self.stack, feats, params)
        z.d.loss(logits["native"], y).backward()
        self.assertIsNone(params["input"].grad)
        self.assertGreater(float(params["uv"].grad.abs().sum()), 0)
        z.d.loss(logits["input"], y).backward()
        self.assertGreater(float(params["input"].grad.abs().sum()), 0)

    def test_committed_reads(self):
        rates = z.priors(self.x, 3)
        bits, audit = z.commit(
            self.stack, self.data, self.history, rates, z.initialize(self.env)
        )
        for k in rates:
            suffix = "" if k == "native" else "_" + k
            self.assertTrue(z.f.equal(bits[k], bits["direct" + suffix]))
            self.assertIn("input" + suffix, bits)
        self.assertTrue(z.f.equal(bits["native"], bits["half"]))
        self.assertTrue(z.f.equal(bits["input"], bits["input_half"]))
        self.assertEqual(audit["incremental_restored"], 3)
        self.assertEqual(audit["prior_restored"], 3)
        self.assertEqual(audit["ordinary_preserved"], 3)
        json.dumps(audit, allow_nan=False)

    def test_shared_environment_omission(self):
        def pooled(gaps):
            cases = {}
            for k, v in zip(z.SHIFTED, gaps, strict=True):
                arm = {"fixed": max(v, 0), "lost": max(-v, 0)}
                cases[k] = {"groups": {"all": {"rows": 4, "arms": {"half": arm}}}}
            return z.pooled_group(cases)

        group = z.d.summary([pooled((3, -1, -1)), pooled((-1, 3, 1))])["all"]
        self.assertEqual(group["rows"], 24)
        self.assertEqual(group["arms"]["half"]["gap"], 4)
        self.assertEqual(group["arms"]["half"]["loo"], 1)


if __name__ == "__main__":
    unittest.main()
