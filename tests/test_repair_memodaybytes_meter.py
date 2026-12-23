"""CPU-only tests of isolated timing, procfs samples and mocked GPU counters."""

import io
import sys
import unittest
from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import rtm_repair_memodaybytes_meter as meter


def batch(i):
    return np.full(8, i % 8, dtype=np.int64)


class MeterTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(meter.time, "monotonic_ns", side_effect=count(0, 1000000))
        )
        self.enterContext(
            patch.object(meter.time, "process_time_ns", side_effect=count(0, 250000))
        )

    def test_cpu_never_loads_or_queries_gpu(self):
        calls = []
        buffer = np.zeros(8, dtype=np.int64)

        def run(i):
            calls.append(i)
            buffer.fill(i)
            return buffer

        samples = [
            io.StringIO("VmRSS:\t23 kB\nVmHWM: 99 kB\n"),
            io.StringIO("Rss: 25 kB\nPss: 17 kB\nPss_Anon: 12 kB\n"),
            io.StringIO("VmHWM: 112 kB\nVmRSS: 34 kB\n"),
            io.StringIO("Pss: 18 kB\n"),
        ]
        with (
            patch.dict(
                sys.modules, {"torch": None, "rtm_repair_memodayjoule_meter": None}
            ),
            patch.object(meter, "_gpu", side_effect=AssertionError),
            patch.object(meter, "_energy", side_effect=AssertionError),
            patch.object(meter.Path, "open", side_effect=samples),
        ):
            out = meter.measure(run, np.int64(3), "cpu")
        self.assertEqual(calls, [0, 1, 2])
        np.testing.assert_array_equal(
            out["pred"], np.repeat(np.arange(3)[:, None], 8, axis=1)
        )
        np.testing.assert_array_equal(out["wallMs"], np.ones(3))
        np.testing.assert_array_equal(out["cpuMs"], np.full(3, 0.25))
        for k in ("incBytes", "allocated", "reserved"):
            np.testing.assert_array_equal(
                out[k], np.zeros(3, dtype=np.int64), strict=True
            )
        self.assertEqual(out["spanNs"], 7000000)
        self.assertEqual(out["durationS"], 0.007)
        self.assertEqual(out["energyJ"], -1.0)
        np.testing.assert_array_equal(out["mJ"], [-1, -1])
        for k, kib in zip(
            ("rssStart", "rssEnd", "pssStart", "pssEnd", "rssPeak"),
            (23, 34, 17, 18, 112),
            strict=True,
        ):
            self.assertEqual(out[k].shape, ())
            self.assertEqual(out[k], 1024 * kib)
        self.assertTrue(
            all(
                isinstance(v, np.ndarray) and v.dtype.kind in "if" for v in out.values()
            )
        )

    def test_unavailable_or_partial_proc_fields(self):
        with patch.object(
            meter.Path,
            "open",
            side_effect=[
                io.StringIO("VmRSS: 4 MB\nVmHWM: 33 kB\n"),
                PermissionError(),
                io.StringIO("VmRSS: 6 kB\nVmHWM: invalid kB\n"),
                FileNotFoundError(),
            ],
        ):
            out = meter.measure(batch, 1, "cpu")
        self.assertEqual(out["rssEnd"], 6144)
        for k in ("rssStart", "rssPeak", "pssStart", "pssEnd"):
            self.assertEqual(out[k], -1)

    def fake_cuda(self):
        cuda, ctx = MagicMock(), MagicMock()
        cuda.memory_allocated.return_value = 400
        cuda.max_memory_allocated.return_value = 600
        cuda.max_memory_reserved.return_value = 900
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": SimpleNamespace(cuda=cuda),
                    "rtm_repair_memodayjoule_meter": SimpleNamespace(
                        Counter=lambda: ctx
                    ),
                },
            )
        )
        self.enterContext(patch.object(meter, "_memory", return_value=(-1, -1, -1)))
        return cuda, ctx

    def test_cuda_per_batch_and_whole_interval(self):
        cuda, ctx = self.fake_cuda()
        cuda.memory_allocated.side_effect = [400, 520]
        reading = ctx.__enter__.return_value.read
        reading.side_effect = [2**40, 2**40 + 12345]
        out = meter.measure(batch, 2, "cuda")
        np.testing.assert_array_equal(out["incBytes"], [200, 80])
        np.testing.assert_array_equal(out["allocated"], [600, 600])
        np.testing.assert_array_equal(out["reserved"], [900, 900])
        np.testing.assert_array_equal(out["mJ"], [2**40, 2**40 + 12345])
        self.assertEqual(out["energyJ"], 12.345)
        self.assertEqual(out["durationS"], 0.005)
        self.assertEqual(reading.call_count, 2)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 2)
        self.assertEqual(cuda.synchronize.call_count, 3)
        ctx.__exit__.assert_called_once()

    def test_nvml_failure_or_counter_reset_never_replays_requests(self):
        _, ctx = self.fake_cuda()
        for endpoints in ([20, 20], [20, 1], [OSError(), 32], [20, RuntimeError()]):
            ctx.__enter__.return_value.read.side_effect = endpoints
            call = MagicMock(side_effect=batch)
            out = meter.measure(call, 1, "cuda")
            call.assert_called_once_with(0)
            self.assertEqual(out["energyJ"], -1.0)
        ctx.__enter__.side_effect = OSError()
        out = meter.measure(batch, 1, "cuda")
        self.assertEqual(out["energyJ"], -1.0)
        np.testing.assert_array_equal(out["mJ"], [-1, -1])

    def test_call_and_peak_failures_are_not_silenced(self):
        cuda, ctx = self.fake_cuda()
        ctx.__enter__.return_value.read.return_value = 1000
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            meter.measure(
                MagicMock(side_effect=RuntimeError("request failed")), 2, "cuda"
            )
        ctx.__exit__.assert_called_once()
        cuda.max_memory_reserved.return_value = 400
        with self.assertRaisesRegex(RuntimeError, "allocator"):
            meter.measure(batch, 1, "cuda")
        self.assertEqual(ctx.__exit__.call_count, 2)

    def test_invalid_inputs(self):
        for n in (0, -2, True, np.bool_(True), 1.25):
            with self.assertRaises(ValueError):
                meter.measure(batch, n, "cpu")
        with self.assertRaises(ValueError):
            meter.measure(batch, 1, "mps")
        with self.assertRaises(ValueError):
            meter.measure(None, 1, "cpu")
        for bad in (
            batch(0)[:7],
            batch(0).astype(np.int32),
            batch(0) - 1,
            batch(0) + 8,
            [0] * 8,
        ):
            with self.assertRaises(ValueError):
                meter.measure(MagicMock(return_value=bad), 1, "cpu")
