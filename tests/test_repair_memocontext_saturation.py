"""R7749 synthetic saturation, nonconstant and provenance checks."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memocontext_saturation as audit


def _record(h, coefficient=1.0):
    context = np.zeros((8, 2), np.float32)
    context[:, 0] = coefficient * np.arange(1, 9)
    metric = np.zeros((513, 8), np.float32)
    metric[-1, 0] = 0.75
    return {
        "h": np.asarray(h, dtype=np.float32),
        "frozen_internal_context_weight": context,
        "frozen_internal_metric_weight": metric,
    }


class MemoContextSaturation(unittest.TestCase):
    def test_nonconstant_coordinates_and_maximum_in_last_block(self):
        # The two rows have different norms. Their normalized first
        # coordinates are +1 and -1, so no observation has zero projection.
        z = audit.diagnose(_record([[2, 2], [-3, 3]]))
        np.testing.assert_array_equal(z["lo"], -np.arange(1, 9))
        np.testing.assert_array_equal(z["hi"], np.arange(1, 9))
        self.assertEqual(z["minAbs"], 1)
        self.assertEqual(z["hRange"], 2)
        self.assertAlmostEqual(z["spread"], 2 * math.tanh(8))
        self.assertAlmostEqual(z["weightRange"], math.tanh(0.75 * math.tanh(1)))

    def test_projection_can_vary_while_weight_is_constant(self):
        z = audit.diagnose(_record([[3, 4], [4, 3]], 64))
        self.assertGreater(z["hRange"], 0)
        self.assertTrue((z["hi"] > z["lo"]).all())
        self.assertGreater(z["minAbs"], 50)
        self.assertEqual(z["spread"], 0)
        self.assertEqual(z["weightRange"], 0)

    def test_rms_floor_and_zero_context(self):
        r = _record([[0, 0], [2e-7, 0]])
        z = audit.diagnose(r)
        self.assertEqual(z["minAbs"], 0)
        self.assertAlmostEqual(z["hRange"], float(r["h"][1, 0]) / 1e-6)
        self.assertAlmostEqual(z["hi"][-1], 8 * z["hRange"])
        r["frozen_internal_metric_weight"].fill(0)
        self.assertEqual(audit.diagnose(r)["weightRange"], 0)

    def test_invalid_weights(self):
        r = _record([[1, 2]])
        r["frozen_internal_context_weight"][0, 0] = np.inf
        with self.assertRaises(ValueError):
            audit.diagnose(r)
        with self.assertRaises(ValueError):
            audit.diagnose(_record([[1, 2, 3]]))

    def test_report_uses_mocked_six_captures_in_order(self):
        calls = []

        def read(key, pin):
            n, name = key
            calls.append((n, name, pin))
            return _record(np.ones((1024, 2)), len(calls))

        def panel(previous):
            return SimpleNamespace(
                previous=previous, MODELS=("qwen", "gemma"), file=lambda n, m: (n, m)
            )

        src = panel(panel(panel(None)))
        src.io = SimpleNamespace(load=read)
        src.REG = "synthetic"
        order = (7705, 7706, 7720, 7721, 7738, 7739)
        src.PINS = {n: str(n) for n in order}
        with patch.dict("sys.modules", {"rtm_repair_memocontext_data": src}):
            metadata, z = audit.report()
        self.assertEqual(
            calls,
            [
                (n, "qwen" if i % 2 == 0 else "gemma", str(n))
                for i, n in enumerate(order)
            ],
        )
        self.assertEqual(metadata["sources"], list(map(str, order)))
        self.assertEqual(metadata["run"], 7749)
        self.assertIn("post hoc", metadata["layout"].lower())
        for k in ("minAbs", "spread", "weightRange", "hRange"):
            self.assertEqual(z[k].shape, (3, 2))
        for k in ("lo", "hi"):
            self.assertEqual(z[k].shape, (3, 2, 8))
        np.testing.assert_array_equal(z["minAbs"], [[1, 2], [3, 4], [5, 6]])


if __name__ == "__main__":
    unittest.main()
