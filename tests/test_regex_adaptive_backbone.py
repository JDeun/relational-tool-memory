"""Check correction on the log-odds scale and the frozen-state replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_regex_adaptive_backbone as m


class TestAdaptiveBackbone(unittest.TestCase):
    def test_calibration_and_restoration(self):
        rng = np.random.default_rng(580300)
        h = rng.integers(3, size=(3, 256, 12))
        v = {
            "history": h,
            "labels": rng.integers(3, size=(3, 256)),
            "test": rng.integers(3, size=(212, 12)),
        }
        proj = rng.normal(size=(16, 80))

        def simulated(reader, z):
            return (z.reshape(-1, 16) @ proj).reshape(-1, 5, 16)

        with (
            patch.object(m.task.old, "N", 212),
            patch.object(m.task.old, "D", 256),
            patch.object(m.parent.net, "extract", simulated),
        ):
            choices, _ = m.parent.first(None, v, read=m.read)
            after, _ = m.parent.answered(
                None, v, np.tile(m.task.PAIRS, (212, 1, 1)), read=m.read
            )
        for flag, r in enumerate((choices, after)):
            full = r["conditional"].copy()
            x = m.extend(r, v["test"], bool(flag))
            p = x["conditional"]
            self.assertEqual(p.shape, (3, 2, 16, 212))
            np.testing.assert_array_equal(p[:, :, 7:14], full[:, :, :7])
            odds = p / (1 - p)
            np.testing.assert_allclose(
                odds[:, :, :7] ** 2,
                odds[:, :, 7:14] * odds[:, :, 15:16],
                atol=1e-10,
                rtol=1e-10,
            )
        for j, fn in enumerate((m.task.old.prior, m.task.prior), 14):
            np.testing.assert_allclose(
                choices["belief"][1, j], fn(v["test"]), atol=1e-12, rtol=0
            )
        np.testing.assert_allclose(
            after["recovered"], after["conditional"][:, :, [0, 7]], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(after["changed"], [212, 212])

    def test_published_inputs(self):
        task = m.task
        v = task.load(task.DEST, task.INPUT)
        self.assertEqual(set(v), {"history", "labels", "test", "novel"})
        _, rebuilt = task.report()
        for name in v:
            np.testing.assert_array_equal(v[name], rebuilt[name])
        self.assertEqual(len(task.PRIMARY_CONTROLS), 14)
        self.assertEqual(set(task.PRIMARY_CONTROLS), set(range(16)) - {0, 7})
