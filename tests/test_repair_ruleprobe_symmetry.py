"""Check opaque label equivariance of the symbolic policy without query labels."""

import unittest

import numpy as np
import rtm_repair_ruleprobe_data as src
import rtm_repair_ruletrust_policy as trust


class Symmetry(unittest.TestCase):
    def test_exchange_opaque_tool_names(self):
        d = trust.inputs()
        history = d["historyExample"].reshape(16, 2, 2, 2)
        receipt = d["receipt"]
        route = d["index"][:, :2].copy()
        original = trust.plans(*trust.observations(d))
        for swap in [np.ones(16, bool), np.arange(16) % 2 == 0, np.arange(16) % 3 == 1]:
            h = history.copy()
            h[swap] = history[swap, ::-1]
            response = d["observed"].copy()
            response[swap] = response[swap, :, ::-1]
            h = h.reshape(64, 2)
            plausible, design = src.plan(h, d["probes"])
            replay = src.infer(
                plausible, design, response, d["example"], route, receipt
            )
            for key in ("chosen", "collision", "counts"):
                np.testing.assert_array_equal(design[key], d[key])
            np.testing.assert_array_equal(replay["survivors"], d["survivors"])
            negate = swap[route @ np.array([2, 1])]
            scores = d["score"] * (1 - 2 * negate)
            np.testing.assert_allclose(replay["score"], scores, rtol=0, atol=1e-12)
            view = {
                "historyExample": h,
                "probes": d["probes"],
                "receipt": receipt,
                "observed": response,
            }
            updated = trust.plans(*trust.observations(view))
            for key in ("state", "category", "aligned"):
                np.testing.assert_array_equal(updated[key], original[key])
