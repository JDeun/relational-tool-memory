"""Exercise the new pre-write choices on real prompt layouts with a tiny CPU model."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import rtm_repair_livevalue_run as runner
import rtm_repair_livevalue_verify as live
import rtm_repair_writevalue_verify as check
from test_repair_reliant_run import Net, tok
from test_repair_valuegrid import _inputs


class PairedReplay(unittest.TestCase):
    def test_mixed_signs(self):
        data, raw, fixed, alpha, estimate, _mass = _inputs(perturb=False)
        g = check.g
        trial = g.decide(data, fixed, [raw, raw], alpha, estimate)
        C = check.confidence(
            trial["q"],
            estimate[1],
            trial["calls"][..., 1, :],
            trial["stopState"][..., 1, :],
        )
        state = trial["stopState"][..., 1, :]
        d, a = check.dev.signals(data, raw["hidden"])
        b = check.p.coefficients()
        policy = check.p.decide(data["index"][:, :2], state, C, [(d, a)] * 2, b)
        signs, confidence = live.src.histories(fixed["labels"][:4], state, C)
        live_inputs = data | {
            "signs": signs,
            "confidence": confidence,
            "benefit": b[:, 0],
        }
        plan = live.s.p.expected(live_inputs, policy, trial)
        route = data["index"][:, :2]
        inputs = data | {"route": route, "variant": data["historyIndex"][:, 3]}
        captures = []
        for i in range(2):
            with redirect_stdout(StringIO()):
                actual = runner.capture(
                    Net(), tok, [1, 2], inputs, "cpu", signs, confidence, b[i, 0]
                )
            actual.update(
                ordinaryError=np.zeros(24),
                ordinaryFirst=np.arange(24),
                ordinaryLast=np.arange(24),
            )
            captures.append(actual)
        res = live.s.evaluate(route[:, 0], plan, [raw] * 2, captures)
        self.assertTrue(res["both"], res)
        live.compare(res, live.check(data["index"], plan, [raw] * 2, captures))
        live_inputs["confidence"][1, 1] = 0.1
        with self.assertRaisesRegex(ValueError, "live inputs"):
            live.s.p.expected(live_inputs, policy, trial)
