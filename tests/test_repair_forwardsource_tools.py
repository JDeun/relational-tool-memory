"""R7378. Exercise two actual tool calls using synthetic assignments, without labels."""

import unittest
from random import Random
from unittest.mock import patch

import numpy as np
import rtm_repair_forward_tools as tools
import rtm_repair_forwardsource_tools as source
from rtm_repair_ruleprobe_tools import _draw


class _RequestInputs:
    """Fail if the selection logic tries to access candidate outputs."""

    def __init__(self, inputs):
        self.inputs = inputs

    def __getitem__(self, item):
        if item != (slice(None), 0):
            raise AssertionError("Only the input column is available")
        return self.inputs


def _replies(g, x):
    return [tools.execute(g, w, x) for w in (0, 1)]


def _fixture():
    bank, probes = tools.bank(), tools.probes()
    anchors, history, active, seen = [], [], [], []
    for s in range(16):
        g, lng = divmod(s, 2)
        start = 2 * lng
        anchors.append(
            [(x, tools.execute(g, 0, x)) for x in bank[g, start : start + 2]]
        )
        for w in (0, 1):
            history.extend(
                (x, tools.execute(g, w, x)) for x in bank[g, 4 + start : 6 + start]
            )
        options = [_replies(g, x) for x in probes[s]]
        j = next(i for i, (a, b) in enumerate(options) if a != b)
        active.append([0, 1, j])
        seen.append([options[0], options[1], options[j]])
    return {
        "anchor": np.array(anchors),
        "historyExample": np.array(history),
        "receipt": np.tile([1, 1, -1, -1], 16),
        "probes": probes,
        "chosen": np.array(active),
        "observed": np.array(seen),
        "ticket": _RequestInputs(bank[:, 8:].ravel()),
    }


class ForwardSourceTools(unittest.TestCase):
    def setUp(self):
        self.d = _fixture()

    def test_real_probes_and_program_identity(self):
        with patch.object(source, "execute", wraps=tools.execute) as calls:
            result = source.second(self.d)
        self.assertEqual(calls.call_count, 32)
        self.assertEqual(result["second"].shape, (16,))
        self.assertEqual(result["response"].shape, (16, 2))
        self.assertEqual(result["second"].dtype.kind, "U")
        self.assertEqual(result["response"].dtype.kind, "U")
        self.assertEqual(result["agree"].dtype.kind, "b")
        self.assertEqual(result["split"].dtype.kind, "b")
        self.assertIn(result["aligned"].dtype.kind, "iu")
        np.testing.assert_array_equal(
            result["agree"], np.tile(np.eye(2, dtype=bool), (16, 1, 1))
        )
        np.testing.assert_array_equal(result["aligned"], np.tile([0, 1], (16, 1)))
        np.testing.assert_array_equal(
            result["split"], np.tile([False, False, True, True], (16, 1))
        )
        # Independently replay the first admissible input using the actual
        # two operations here, never as the planner's filter.
        used = set(tools.bank().flat) | set(self.d["probes"].flat)
        rng = Random(7378039)
        for s, x in enumerate(result["second"]):
            while True:
                candidate = _draw(rng, (False, False))
                if candidate not in used and len(set(_replies(s // 2, candidate))) == 2:
                    break
            self.assertEqual(x, candidate)
            used.add(x)
            self.assertEqual(result["response"][s].tolist(), _replies(s // 2, x))

    def test_swapped_observations_without_answers(self):
        original = source.second(self.d)
        seen = self.d["observed"]
        seen[::2, 2] = seen[::2, 2, ::-1].copy()
        seen[:, :2] = "not used"
        swapped = source.second(self.d)
        for key in ("second", "response", "split"):
            np.testing.assert_array_equal(swapped[key], original[key])
        for key in ("agree", "aligned"):
            np.testing.assert_array_equal(swapped[key][::2], original[key][::2, ::-1])
            np.testing.assert_array_equal(swapped[key][1::2], original[key][1::2])

    def test_relative_signs_and_history_order(self):
        before = source.second(self.d)
        self.d["receipt"][::2] *= -1
        flipped = source.second(self.d)
        np.testing.assert_array_equal(flipped["aligned"], np.tile([2, 3], (16, 1)))
        np.testing.assert_array_equal(
            flipped["split"], np.tile([True, True, False, False], (16, 1))
        )
        np.testing.assert_array_equal(flipped["second"], before["second"])
        history = self.d["historyExample"].reshape(16, 4, 2)
        history[:, [0, 2]] = history[:, [2, 0]]
        restored = source.second(self.d)
        for key in before:
            np.testing.assert_array_equal(restored[key], before[key])

    def test_skip_duplicate_inputs(self):
        existing = self.d["ticket"].inputs[0]
        with patch.object(
            source,
            "_draw",
            side_effect=iter([existing, *source.second(self.d)["second"]]),
        ):
            result = source.second(self.d)
        self.assertNotIn(existing, result["second"])

    def test_reject_unidentified_or_inconsistent_program(self):
        self.d["observed"][0, 2, 1] = self.d["observed"][0, 2, 0]
        with self.assertRaises(ValueError):
            source.second(self.d)
        self.d["anchor"][0, 0, 1] = "999 999 999"
        with self.assertRaises(ValueError):
            source.second(self.d)
