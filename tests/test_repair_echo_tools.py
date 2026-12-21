"""Check cache interventions without giving the wrapper any target setting."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_echo_tools as echo


class EchoTools(unittest.TestCase):
    def test_actual_cache_read_and_isolated_bypass(self):
        calls = []

        def call(tool, enabled, stage):
            calls.append((tool, enabled, stage))
            return f"{tool}@{stage}", str(enabled)

        with patch.object(echo.tools, "call", side_effect=call):
            recorder = echo.Recorder(1, 2, 0, True)
            self.assertEqual(recorder.trace(), ("2@0", ("1", "1", "0", "1")))
            self.assertEqual(
                calls, [(1, 1, 0), (2, 1, 0), (2, 1, 0), (2, 0, 0), (2, 1, 0)]
            )
            recorder.cached_a = -1
            self.assertEqual(echo.isolated(2, 1, 0), ("2@0", "1"))
            self.assertEqual(recorder.read_b(), ("2@0", "0"))
            independent = echo.Recorder(1, 2, 0, False)
            self.assertEqual(independent.trace(), ("2@0", ("1",) * 4))

    def test_failed_intervention_restores_cache(self):
        def fail_on_edit(tool, enabled, stage):
            if enabled == 0:
                raise RuntimeError("unavailable")
            return "input", "response"

        with patch.object(echo.tools, "call", side_effect=fail_on_edit):
            recorder = echo.Recorder(0, 1, 0, True)
            with self.assertRaises(RuntimeError):
                recorder.trace()
            self.assertEqual(recorder.cached_a, 1)
            self.assertEqual(recorder.read_b(), ("input", "response"))

    def test_bad_states_and_nonidentifying_calls(self):
        with patch.object(echo.tools, "call", return_value=("x", "constant")):
            for stage in (1, 2):
                with self.assertRaises(ValueError):
                    echo.Recorder(1, 2, stage, True)
            with self.assertRaises(ValueError):
                echo.Recorder(2, 2, 0, False)
            for sign in (-2, 0, 2, 1.0):
                with self.assertRaises(ValueError):
                    echo.isolated(2, sign, 0)
            with self.assertRaises(ValueError):
                echo.fixtures()

    def test_library_interventions(self):
        denied = AssertionError("Unexpected external access")
        with (
            patch("builtins.open", side_effect=denied),
            patch("io.open", side_effect=denied),
            patch("socket.socket", side_effect=denied),
        ):
            data = echo.fixtures()
        pairs, changed = data["pairs"], data["changed"]
        observed, isolated = data["observed"], data["isolated"]
        self.assertEqual(pairs.shape, (56, 2))
        self.assertEqual(
            {tuple(x) for x in pairs},
            {(a, b) for a in range(8) for b in range(8) if a != b},
        )
        self.assertEqual(data["inputs"].shape, (56, 3, 2))
        self.assertEqual(observed.shape, (56, 3, 2, 4))
        self.assertEqual(isolated.shape, (56, 3, 2, 2))
        for key in ("inputs", "observed", "isolated"):
            self.assertEqual(data[key].dtype.kind, "U")
        np.testing.assert_array_equal(
            changed, np.tile([[0, 1], [0, -1], [0, -1]], (56, 1, 1))
        )
        self.assertTrue((observed[:, 1:, 1] == "").all())
        self.assertTrue((isolated[..., 0] != isolated[..., 1]).all())
        for i, (a, b) in enumerate(pairs):
            for stage in range(3):
                for role, tool in enumerate((a, b)):
                    for bit in (0, 1):
                        self.assertEqual(
                            echo.tools.call(tool, bit, stage),
                            (
                                data["inputs"][i, stage, role],
                                isolated[i, stage, role, bit],
                            ),
                        )
                expected = isolated[i, stage, 1, int(stage == 0)]
                self.assertEqual(observed[i, stage, 0].tolist(), [expected] * 4)
            off, on = isolated[i, 0, 1]
            self.assertEqual(observed[i, 0, 1].tolist(), [on, on, off, on])
