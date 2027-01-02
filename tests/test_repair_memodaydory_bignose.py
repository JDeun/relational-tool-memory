import json
import unittest

import rtm_repair_memodaydory_bignose as m
import torch


class BignoseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.o.t.setup()
        cls.stack = m.o.t.make(9309001)
        raw = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=m.D)
        x = torch.arange(32, dtype=m.D).reshape(4, 8).cos()
        signs = torch.tensor([[1, -1], [-1, 1], [1, 1], [-1, -1]], dtype=m.D)
        wiring = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]])
        world = m.d.World(m.d.Inputs(x, raw), signs, wiring, 9309002)
        polarity = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=m.D)
        noise = torch.tensor(
            [[1, 1, -1], [1, -1, 1], [1, 1, -1], [-1, 1, 1]], dtype=m.D
        )
        cls.sample = m.Sample(world, polarity, noise)
        uv = torch.arange(16, dtype=m.D).reshape(2, 8).sin() / 4
        w = torch.linspace(-0.1, 0.8, 9, dtype=m.D)
        pair = torch.stack((w, -w / 2))
        cls.params = {
            "tensor": torch.arange(24, dtype=m.D).reshape(4, 3, 2) / 50,
            "uv": uv,
            "early_uv": uv,
            "native": w,
            "old": w,
            "early": w,
            "retrain": w,
            "input": pair,
            "h1": pair,
            "hidden": pair,
        }

    def test_only_disputed_rows_expose_a_third_response(self):
        device = m.Device(self.sample.polarity, self.sample.noise)
        requests = []

        def ask(mask):
            requests.append(mask.nonzero().flatten().tolist())
            return device.ask(mask)

        result = m.correct(self.sample.world.visible.report, "adaptive", ask)
        self.assertEqual(requests, [[0, 1, 2, 3], [0, 1, 2, 3], [1, 3]])
        self.assertEqual(result.tolist(), [1, -1, -1, 1])
        self.assertEqual(device.calls.tolist(), [2, 3, 2, 3])
        full, calls = m.observe(self.sample, "three")
        self.assertTrue(torch.equal(result, full.report))
        self.assertEqual(calls.tolist(), [3] * 4)

    def test_raw_one_two_queries(self):
        for count, (mode, expected) in enumerate(
            [
                ("raw", [1, -1, 1, -1]),
                ("one", [1, -1, -1, -1]),
                ("two", [1, 0, -1, 0]),
            ]
        ):
            data, calls = m.observe(self.sample, mode)
            self.assertEqual(data.report.tolist(), expected)
            self.assertEqual(calls.tolist(), [count] * 4)

    def test_dispute_bypasses_residual_and_averages_logits(self):
        data, _ = m.observe(self.sample, "two")
        clean = m.d.route(self.stack, data)
        bits = m.predict(self.stack, data, clean, self.params)
        zero = data.report == 0
        score = m.d.linear(clean.h3[zero], self.params["native"])
        self.assertTrue(torch.equal(bits["native"][zero], m.f.sign(score)))
        self.assertTrue(torch.equal(bits["direct"], bits["native"]))
        logits = m.d.linear(data.x[zero], self.params["input"].mean(0))
        self.assertTrue(torch.equal(bits["input"][zero], m.f.sign(logits)))

    def test_fixed_decisions_and_metrics(self):
        _, _, checks, modes, costs = m.commit(self.stack, self.sample, self.params)
        self.assertEqual(checks["saved_checks"], 2)
        self.assertEqual(checks["ignored_two"], 2)
        self.assertEqual(checks["reapplied"], 4)
        y = torch.tensor([-1, 1, 1, -1])
        summary = m.compare(self.sample, y, modes, costs)
        self.assertEqual(summary["negative"]["adaptive"]["checks"], 5)
        self.assertEqual(summary["positive"]["adaptive"]["checks"], 5)
        self.assertEqual(summary["all"]["raw"]["checks"], 0)
        for path in m.PATHS:
            self.assertEqual(summary["all"]["three"][path + "_fixed"], 0)
            self.assertEqual(summary["all"]["three"][path + "_lost"], 0)
        json.dumps(m.summarize([{"policies": summary}]), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
