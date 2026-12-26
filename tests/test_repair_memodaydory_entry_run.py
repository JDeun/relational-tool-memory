"""Physical layer counts, original row order and boundaries on unrelated inputs."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_entry_run as run


@unittest.skipIf(torch is None, "requires torch")
class TraceTests(unittest.TestCase):
    def test_prefix_and_remaining_margins(self):
        self.enterContext(patch.object(run.core, "YN", (1, 2)))
        cfg, w, (x,) = run.learn.base.examples(torch.float32, [817052])
        net = run.Observed(cfg, w, chunk=2)
        rng = np.random.default_rng(817052)
        params = (rng.normal(size=8), rng.normal(size=16), np.eye(8)[0])
        for bad in (-1, 256, True):
            with self.assertRaises(ValueError):
                run.trace(net, x, params, True, bad)
        for signed in (True, False):
            full = run.trace(net, x, params, signed, 255)
            short = run.trace(net, x, params, signed, 130)
            empty = run.trace(net, x, params, signed, 0)
            for record, n in ((full, 8), (short, 2), (empty, 0)):
                self.assertEqual(
                    record["peak"], max(record["prefix"], record["suffix"])
                )
                self.assertEqual(record["prefix"], full["prefix"])
                for key in ("amp", "h", "g"):
                    self.assertTrue(record[key].flags.owndata)
                    np.testing.assert_array_equal(record[key], full[key])
                np.testing.assert_array_equal(record["calls"], [8] * 12 + [n] * 40)
                self.assertEqual(int(record["keep"].sum()), n)
                np.testing.assert_allclose(
                    record["tail"], full["tail"] * record["keep"], rtol=2e-5, atol=2e-5
                )
            np.testing.assert_array_equal(np.flatnonzero(short["keep"]), [1, 7])
