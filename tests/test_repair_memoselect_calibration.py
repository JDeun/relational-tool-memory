"""Independent training-mass and live reconstruction checks for R7566."""

import unittest

import numpy as np
import torch
from rtm_repair_memoaudit_verify import _RATES, _audit
from rtm_repair_memolearn_layer import rms
from rtm_repair_memoselect_layer import Select, blend
from rtm_repair_memoselect_run import answers, posterior
from test_repair_memocenter_layer import Curve, example


class CalibrationTest(unittest.TestCase):
    def test_hidden_and_audited_joint_mass(self):
        total = np.zeros((3, 2, 2, 2), np.int64)
        for left, right in _RATES:
            flags = _audit(int(left), int(right))
            flags[0] += 20**8
            for w, i, j in np.ndindex(2, 2, 2):
                n = (left if i else 20 - left) * (right if j else 20 - right)
                total[:, i ^ w, j ^ w, w] += n * flags
        np.testing.assert_allclose(
            posterior(), total / (20 * 20**10), rtol=0, atol=1e-14
        )

    def test_live_rebuild(self):
        rec, net, _ = example(10)
        gate = Select()
        torch.nn.init.normal_(gate.score[-1].weight, std=0.23)
        a, b, c, d = torch.randn(4, 10, 16) * 0.1
        q = torch.randn(10, 2, 16) * 0.1
        t = Curve()
        z = answers(t, rec, [gate] * 4, [net] * 4, (a, b, q, c), d, torch.ones(3) / 3)
        from rtm_repair_memoselect_layer import candidates, triple

        edits, signals = candidates(t, rec, net, triple(a, b, q), "feedback")
        torch.testing.assert_close(signals, z["channels"][0])
        v = blend(edits, z["weights"][0, 0])
        torch.testing.assert_close(v, z["liveStep"])
        h = rec["h"] + rms(rec["h"]) * v
        torch.testing.assert_close(
            t.project(t.replay(h, rec["skip"], rec["aux"])), z["logits"][0, 0]
        )
