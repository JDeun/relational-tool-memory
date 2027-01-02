import unittest
from fractions import Fraction as Q
from unittest.mock import patch

import rtm_repair_memodaydory_nightjar as n
import torch


class CalibrationAndRouting(unittest.TestCase):
    def test_joint_masses_and_repeated_tools(self):
        theta = Q(1, 4), Q(3, 4), Q(1, 2)
        self.assertEqual(n.likelihood(theta, 1, 2), (Q(3, 64), Q(3, 16)))
        self.assertEqual(n.conditional(*n.likelihood(theta, 1, 2)), Q(1, 5))
        self.assertEqual(sum(p for p, _ in n.law(theta)), Q(1, 4))
        with patch.object(n, "GRID", (theta, (Q(3, 4), Q(3, 4), Q(1, 2)))):
            self.assertEqual(n.calibrate([]), (Q(1, 2), Q(1, 2)))
            x = n.calibrate([1])
            expected = x[0] ** 2 / (x[0] ** 2 + x[1] ** 2)
            self.assertEqual(n.calibrate([1, 1])[0], expected)

    def test_joint_integration_and_plugin_differ(self):
        # First environment often selects A with highly reliable probes.
        # Mixing pi and u separately loses their covariance.
        first = Q(3, 4), Q(3, 4), Q(1, 2)
        second = Q(1, 4), Q(1, 4), Q(1, 2)
        with patch.object(n, "GRID", (first, second)):
            w = Q(1, 2), Q(1, 2)
            self.assertEqual(n.mean_parameters(w), (Q(1, 2),) * 3)
            self.assertEqual(n.predictive(w, 1, 1), (Q(5, 16), Q(1, 4)))
            self.assertEqual(n.conditional(*n.predictive(w, 1, 1)), Q(5, 9))
            self.assertEqual(
                n.conditional(*n.likelihood(n.mean_parameters(w), 1, 1)), Q(1, 2)
            )

    def test_forced_weights_independent_of_environment(self):
        with patch.object(
            torch,
            "randint",
            side_effect=[torch.tensor([0, 1, 0, 1]), torch.tensor([3, 3, 0, 0])],
        ):
            w, y = n.forced(None, 4)
        self.assertEqual(y.tolist(), n.u.SIGNS.T.repeat(2, 1).tolist())
        torch.testing.assert_close(
            w[:, 0] * 9, torch.tensor([8, 4, 5, 1], dtype=n.k.DT)
        )

    def test_exact_tie_break_and_channel_shape(self):
        pred = n.channel_rule([Q(1, 2) - Q(1, 10**30), Q(1, 2)])
        self.assertEqual(pred.shape, (2, 2, 4))
        self.assertTrue(torch.equal(pred[0], n.u.SIGNS.T.flip(0)))
        self.assertTrue(torch.equal(pred[1], pred[0]))

    def test_expected_fix_loss_share_one_channel(self):
        p_a = n.channel_rule([Q(1)] * 6)
        p_b = n.channel_rule([Q(0)] * 6)
        theta = Q(3, 4), Q(1, 2), Q(1, 2)
        metrics = n.score(
            {"selected": p_a, "majority": p_b, "split": torch.stack((p_a[0], p_b[1]))},
            theta,
        )
        self.assertEqual(metrics["fixed"], "3/8")
        self.assertEqual(metrics["lost"], "1/8")
        self.assertEqual(metrics["accuracy"]["selected"]["both"], "7/8")
        self.assertEqual(metrics["accuracy"]["split"]["both"], "1/2")
        self.assertEqual(metrics["accuracy"]["split"]["pooled"], "3/4")

    def test_drop_whole_environment(self):
        def row(a):
            control = {q: "1/2" for q in n.METRICS}
            data = {key: control for key in (*n.DIRECT, "oracle")}
            data["selected"] = {q: a for q in n.METRICS}
            return {
                "accuracy": data,
                "fixed": "0",
                "lost": "0",
                "mismatch": dict.fromkeys(n.DIRECT, 0),
            }

        out = n.summarize(
            [
                {"environments": [row("1"), row("1/4")]},
                {"environments": [row("1/2"), row("1/2")]},
            ]
        )
        self.assertEqual(out["accuracy"]["selected"]["pooled"], "9/16")
        self.assertEqual(out["vs_direct"]["posterior"]["min_drop"], "-1/8")
        self.assertEqual(out["vs_direct"]["posterior"]["wins"], 1)

    def test_one_channel_per_tool_with_asymmetric_noise(self):
        channel_draw = torch.tensor([[0], [4]])
        probe_draw = torch.tensor([[0, 3, 5, 4, 7], [0, 1, 4, 6, 7]])
        with patch.object(torch, "randint", side_effect=[channel_draw, probe_draw]):
            counts = n.calibration_tools(None, (Q(1, 2), Q(5, 8), Q(7, 8)))
        self.assertEqual(counts, [3, 1])

    def test_predict_uses_exact_posterior_control(self):
        fake = {"channel": None, "selected": None}
        with (
            patch.object(n.k, "selected", return_value=None),
            patch.object(n.k, "predict", return_value=(fake, {})),
        ):
            methods, _ = n.predict(None, None, [Q(1, 2) - Q(1, 10**30), Q(1, 2)])
        self.assertNotIn("channel", methods)
        self.assertTrue(torch.equal(methods["posterior"][1], n.u.SIGNS.T.flip(0)))
