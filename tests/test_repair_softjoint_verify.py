import unittest

import numpy as np
import rtm_repair_softjoint_verify as v


class IndependentReplay(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7167)
        fixed = {
            "readers": rng.normal(size=(6, 12, 128)),
            "signal": rng.normal(size=(8, 128)),
        }
        raw = rng.normal(size=(2, 40, 128, 2, 2)).astype(np.float32)
        p = v.p
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        target = {
            "q": rng.random((4, 16)),
            "matches": p.H[:, :, None, None]
            * np.array([1, -1])[None, None, :, None]
            * np.ones(16),
        }
        b = p.belief_table(target["q"], target["matches"])
        x = p.scores(fixed, raw)
        d = p.decide(b, x, idx[:, 0] * 2 + idx[:, 1])
        policy = {"belief": b, "decision": d, "margins": x}
        passed = np.ones(2, bool)
        result = v.score.evaluate(d, idx, passed)
        self.args = (
            policy,
            target,
            v.margins(fixed, raw),
            idx,
            passed,
            result,
            result["mean"][..., 0, :].copy(),
        )

    def test_replay(self):
        self.assertLess(v.validate(*self.args)["identityError"].max(), 1e-12)
        self.args[-1][0, 1, 0, 1] += 0.001
        with self.assertRaisesRegex(ValueError, "R7163"):
            v.validate(*self.args)

    def test_changed_decision(self):
        self.args[0]["decision"][0, 1, 0, 1, 0, 0, 5, 5] = 2
        with self.assertRaisesRegex(ValueError, "Vote"):
            v.validate(*self.args)
