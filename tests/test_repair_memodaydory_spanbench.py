"""Exercise the span timing protocol with fake kernels, timestamps and memory."""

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
    import rtm_repair_memodaydory_spanbench as bench


@unittest.skipIf(torch is None, "requires torch")
class SpanBench(unittest.TestCase):
    def test_mock_cli_timing_and_lifetimes(self):
        for method, length in (("sweep", 16), ("replay", 64)):
            with self.subTest(method=method, length=length):
                self._fake_process(method, length)

    def _fake_process(self, method, length):
        events = []
        tensors = (torch.zeros(2), torch.ones(3))
        spans = ((0, 1), (2, 4)) if length == 16 else ((1, 2), (1, 5), (3, 8))
        last = None
        peak = iter((1234, 2345))
        times = list(range(15, 0, -1))
        clock = iter(t for i, d in enumerate(times) for t in (i * 100, i * 100 + d))
        validate = bench._validate

        def sample(seed, dtype, size, *, bench):
            events.append("sample")
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(
                (seed, dtype, size, bench), (979720, torch.float32, length, True)
            )
            return tensors

        def windows(size, *, bench):
            events.append("windows")
            self.assertEqual(size, length)
            self.assertIs(bench, True)
            return spans

        def kernel(inputs, intervals):
            nonlocal last
            events.append("kernel")
            self.assertTrue(torch.is_inference_mode_enabled())
            if last is not None:
                self.assertIsNone(last())
            self.assertIs(inputs, tensors)
            self.assertIs(intervals, spans)
            result = torch.zeros((1, len(spans), 4, 16), dtype=torch.float32)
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
            "rtm_repair_memodaydory_span": SimpleNamespace(
                sample=sample,
                windows=windows,
                sweep=kernel if method == "sweep" else forbidden,
            ),
            "rtm_repair_memodaydory_spancheck": SimpleNamespace(
                replay=kernel if method == "replay" else forbidden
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
            ["sample", "windows", "peak", "kernel", "validate"]
            + ["clock", "kernel", "clock", "validate"] * 15
            + ["peak"],
        )
        self.assertEqual(
            json.loads(out.getvalue()),
            {
                "method": method,
                "length": length,
                "windowCount": len(spans),
                "ns": times,
                "medianNs": 8,
                "p95Ns": 14.3,
                "prePeakBytes": 1234,
                "peakBytes": 2345,
                "growthBytes": 1111,
                "inputBytes": 20,
                "outputBytes": len(spans) * 4 * 16 * 4,
                "python": bench.platform.python_version(),
                "torch": str(torch.__version__),
                "platform": "mock-platform",
                "threads": 1,
            },
        )

    def test_invalid_output(self):
        good = torch.zeros((1, 5, 4, 16), dtype=torch.float32)
        bad = good.clone()
        bad[0, 4, -1, -1] = float("nan")
        for output in (bad, good[:, :4], good.double(), good.unsqueeze(0), None):
            with self.assertRaises(ValueError):
                bench._validate(output, 5)

    def test_empty_windows_prevent_calls(self):
        def forbidden(*args):
            self.fail("Attempted a kernel with no windows")

        fake_modules = {
            "rtm_repair_memodaydory_span": SimpleNamespace(
                sample=lambda *a, **kw: (torch.ones(1),),
                windows=lambda *a, **kw: (),
                sweep=forbidden,
            ),
            "rtm_repair_memodaydory_spancheck": SimpleNamespace(replay=forbidden),
        }
        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(torch, "set_num_threads"),
            self.assertRaises(ValueError),
        ):
            bench.benchmark("replay", 16)

    def test_invalid_cli_does_not_run(self):
        with patch.object(bench, "benchmark") as run, redirect_stderr(StringIO()):
            for argv in ([], ["sweep", "32"], ["all", "16"], ["replay", "64", "16"]):
                with self.assertRaises(SystemExit):
                    bench.main(argv)
            run.assert_not_called()
