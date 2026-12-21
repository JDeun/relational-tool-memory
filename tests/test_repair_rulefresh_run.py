import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_rulefresh_run as r
import torch


class Stages(unittest.TestCase):
    def test_payload(self):
        from pathlib import Path

        from rtm_repair_rulefresh_check import verify

        f = r.src.io.load(r.src.DEST, r.src.PINS[7354])
        self.assertLessEqual(verify(f), 1e-12)
        with (
            patch.object(r.old.base, "run") as base,
            patch.object(r.src.io, "load", return_value=f),
        ):
            r.collect("qwen", "net", Path("in"), "out")
        self.assertEqual(base.call_args.kwargs["base"], 7354)
        params = base.call_args.kwargs["capture_fn"].keywords
        self.assertEqual(set(params), {"mass", "reindex", "general"})
        route = f["index"][:, :2]
        solver = r.old.Hypotheses(params["mass"], params["reindex"], route)
        series = [
            f["soft"],
            f["score"][3],
            f["score"][0],
            f["placebo"],
            f["score"][6],
            f["score"][0],
        ]
        for stage in range(9, 31):
            orientation = np.zeros(128, int)
            if stage < 29:
                orientation[:] = (stage - 9) % 4
            elif stage == 29:
                orientation[route[:, 0] == 2] = 1
            h = np.ones((16, 2), int)
            if stage < 29:
                h[:] = r.src.STATES[orientation[0]]
            elif stage == 29:
                h[4:6] = -1
            signs = f["receipt"] * np.tile(h, (1, 2)).flatten()
            got = solver(torch.tensor(signs), stage).numpy().reshape(128, 2)
            target = series[(stage - 9) // 4]
            np.testing.assert_allclose(got[:, 0], target[orientation, np.arange(128)])
            np.testing.assert_array_equal(got[:, 0], -got[:, 1])
