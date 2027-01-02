import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_latepair_run as prior
import rtm_repair_queryshift_verify as v
from test_repair_queryshift_run import run
from test_repair_reliant_run import Net, tok


class Checks(unittest.TestCase):
    def test_marker_reads_and_negative_control(self):
        data, new = run()
        data["index"] = np.column_stack((data["route"], np.zeros(128, int)))
        data["historyIndex"] = np.tile(data["variant"][:, None], (1, 4))
        with redirect_stdout(StringIO()):
            old = prior.capture(Net(), tok, [1, 2], data, "cpu")
        for x in (new, old):
            x.update(
                ordinaryError=np.zeros(24),
                ordinaryFirst=np.arange(24),
                ordinaryLast=np.arange(24),
            )
        fake = {
            "bank": np.zeros((2, 4, 68, 128), np.int8),
            "grid": np.zeros((2, 4, 81, 128), np.int8),
        }
        order = data["order"]
        labels = np.empty((4, 64), int)
        labels[:, order] = old["labels"][7:11, :, 0]
        d = old["drop"][7:11]
        with patch.object(v.p.gain, "relation", return_value=(labels, d)):
            inputs = data, fake, [(new, old)] * 2
            fixed = v.p.decide(*inputs)
            v.check(*inputs, fixed)
            self.assertTrue(fixed["passed"].all())
        new["edited"][2, 5, 0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "displacement"):
            v.verify_trace(data, new, old)
