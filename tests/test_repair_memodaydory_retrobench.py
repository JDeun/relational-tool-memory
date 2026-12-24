"""Exercise the timing protocol with fake kernels, timestamps and memory."""

import json
import sys
import unittest
import weakref
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_retrobench as bench


@unittest.skipIf(torch is None, "requires torch")
class RetroBench(unittest.TestCase):
    def test_process_peak_unit_conversion(self):
        usage = SimpleNamespace(ru_maxrss=1234)
        for system, scale in (("darwin", 1), ("linux", 1024)):
            with (
                self.subTest(system=system),
                patch.object(sys, "platform", system),
                patch.object(bench.resource, "getrusage", return_value=usage) as read,
            ):
                self.assertEqual(bench._peak_bytes(), 1234 * scale)
                read.assert_called_once_with(bench.resource.RUSAGE_SELF)

    def test_mock_cli_timing_and_lifetimes(self):
        for method, length in (("adjoint", 16), ("replay", 64)):
            with self.subTest(method=method, length=length):
                self._fake_process(method, length)

    def _fake_process(self, method, length):
        events = []
        tensors = (torch.zeros(2), torch.ones(3))
        last = None
        peak = iter((1234, 2345))
        times = list(range(15, 0, -1))
        clock = iter(t for i, d in enumerate(times) for t in (i * 100, i * 100 + d))
        validate = bench._validate

        def sample(seed, dtype, size, *, bench):
            events.append("sample")
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(
                (seed, dtype, size, bench), (979620, torch.float32, length, True)
            )
            return tensors

        def kernel(*args):
            nonlocal last
            events.append("kernel")
            self.assertTrue(torch.is_inference_mode_enabled())
            if last is not None:
                self.assertIsNone(last())
            for x, y in zip(tensors, args, strict=True):
                self.assertIs(x, y)
            result = torch.zeros((1, 5, length, 4, 16), dtype=torch.float32)
            last = weakref.ref(result)
            return result

        def forbidden(*args):
            self.fail("Unselected kernel was invoked")

        def checked(value, size):
            events.append("validate")
            validate(value, size)

        def tick():
            events.append("clock")
            return next(clock)

        def memory():
            events.append("peak")
            return next(peak)

        fake_modules = {
            "rtm_repair_memodaydory_retro": SimpleNamespace(
                sample=sample, adjoint=kernel if method == "adjoint" else forbidden
            ),
            "rtm_repair_memodaydory_retrocheck": SimpleNamespace(
                expanded=kernel if method == "replay" else forbidden
            ),
        }
        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(torch, "set_num_threads") as set_threads,
            patch.object(torch, "get_num_threads", return_value=1),
            patch.object(bench, "perf_counter_ns", tick),
            patch.object(bench, "_validate", checked),
            patch.object(bench, "_peak_bytes", memory),
            patch.object(bench.platform, "platform", return_value="mock-platform"),
            redirect_stdout(StringIO()) as out,
        ):
            bench.main([method, str(length)])
            set_threads.assert_called_once_with(1)
        self.assertIsNone(last())
        self.assertEqual(
            events,
            ["sample", "peak", "kernel", "validate"]
            + ["clock", "kernel", "clock", "validate"] * 15
            + ["peak"],
        )
        self.assertEqual(
            json.loads(out.getvalue()),
            {
                "method": method,
                "length": length,
                "ns": times,
                "medianNs": 8,
                "p95Ns": 14.3,
                "prePeakBytes": 1234,
                "peakBytes": 2345,
                "growthBytes": 1111,
                "inputBytes": 20,
                "outputBytes": 5 * length * 4 * 16 * 4,
                "python": bench.platform.python_version(),
                "torch": str(torch.__version__),
                "platform": "mock-platform",
                "threads": 1,
            },
        )

    def test_invalid_output(self):
        bad = torch.zeros((1, 5, 16, 4, 16))
        bad[0, 4, -1, -1, -1] = float("nan")
        for output in (bad, bad[:, :4].clone(), None):
            with self.assertRaises(ValueError):
                bench._validate(output, 16)

    def test_invalid_cli_does_not_run(self):
        with patch.object(bench, "benchmark") as run, redirect_stderr(StringIO()):
            for argv in ([], ["adjoint", "32"], ["all", "16"], ["replay", "64", "16"]):
                with self.assertRaises(SystemExit):
                    bench.main(argv)
            run.assert_not_called()
