"""CPU-only mocks for the NVML interface and rotated arm-block timing."""

import ctypes as ct
import gc
import unittest
from itertools import count
from unittest.mock import MagicMock, patch

import numpy as np
import rtm_repair_memodayjoule_meter as meter


def put(pointer, kind, value):
    ct.cast(pointer, ct.POINTER(kind))[0] = value
    return 0


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.lib = self.enterContext(patch.object(ct, "CDLL")).return_value
        self.lib.nvmlInit_v2.return_value = self.lib.nvmlShutdown.return_value = 0
        self.lib.nvmlDeviceGetCount_v2.side_effect = lambda dst: put(dst, ct.c_uint, 1)
        self.lib.nvmlDeviceGetHandleByIndex_v2.side_effect = lambda i, dst: put(
            dst, ct.c_void_p, 17
        )
        self.lib.nvmlDeviceGetTotalEnergyConsumption.side_effect = lambda h, dst: put(
            dst, ct.c_ulonglong, 2**40 + 77
        )

    def test_millijoules_do_not_truncate(self):
        with meter.Counter() as counter:
            self.assertEqual(counter.read(), 2**40 + 77)
        self.lib.nvmlShutdown.assert_called_once_with()
        with self.assertRaises(RuntimeError):
            counter.read()

    def test_device_and_query_failures_close_library(self):
        self.lib.nvmlDeviceGetTotalEnergyConsumption.side_effect = lambda *_: 3
        with (
            self.assertRaisesRegex(RuntimeError, "NVML status 3"),
            meter.Counter() as counter,
        ):
            counter.read()
        self.lib.nvmlDeviceGetCount_v2.side_effect = lambda dst: put(dst, ct.c_uint, 2)
        with self.assertRaisesRegex(RuntimeError, "exactly one"), meter.Counter():
            self.fail("multiple devices accepted")
        self.assertEqual(self.lib.nvmlShutdown.call_count, 2)


class MeasurementTests(unittest.TestCase):
    def setup_capture(self, readings):
        cuda = MagicMock()
        cuda.memory_allocated.return_value = 200
        cuda.max_memory_allocated.return_value = 500
        self.enterContext(patch.object(meter, "_cuda", return_value=cuda))
        ctx = self.enterContext(patch.object(meter, "Counter")).return_value
        counter = ctx.__enter__.return_value
        counter.read.side_effect = readings
        self.enterContext(
            patch.object(meter.time, "monotonic_ns", side_effect=count(0, 1000000))
        )
        self.calls = []

        def entry(arm):
            def run(i):
                self.calls.append((arm, i))
                return np.full(8, (arm + i) % 8, dtype=np.int64)

            return run

        return [entry(arm) for arm in range(4)], ctx, counter

    def test_index_by_arm_and_exclude_warmups(self):
        entries, ctx, counter = self.setup_capture(count(100, 7))
        enabled = gc.isenabled()
        result = meter.measure(entries, "cuda")
        self.assertEqual(gc.isenabled(), enabled)
        plan = np.array([[0, 1, 3, 2], [1, 3, 2, 0], [3, 2, 0, 1], [2, 0, 1, 3]])
        np.testing.assert_array_equal(result["plan"], plan)
        self.assertEqual(counter.read.call_count, 32)
        ctx.__exit__.assert_called_once()
        self.assertEqual(len(self.calls), 144)
        self.assertCountEqual(
            self.calls[:16], [(a, i) for a in range(4) for i in range(4)]
        )
        for pos, arm in enumerate(plan.flat):
            b = pos // 4
            j = 16 + 8 * pos
            self.assertEqual(
                self.calls[j : j + 8], [(arm, i) for i in range(8 * b, 8 * b + 8)]
            )
            np.testing.assert_array_equal(
                result["mJ"][b, arm], [100 + 14 * pos, 107 + 14 * pos]
            )
        np.testing.assert_array_equal(result["spanNs"], 17000000)
        self.assertEqual(result["spanNs"].dtype, np.int64)
        self.assertEqual(result["time"].shape, (32, 4, 4))
        np.testing.assert_array_equal(result["time"][:, :, 0], 1)
        np.testing.assert_array_equal(result["time"][:, :, 2], 300)
        np.testing.assert_array_equal(result["time"][:, :, 3], 500)
        expected = (np.arange(32)[:, None] + np.arange(4)) % 8
        np.testing.assert_array_equal(
            result["timedPred"], np.repeat(expected[:, :, None], 8, axis=2)
        )

    def test_reset_and_stalled_counter_abort(self):
        for trace in ([100, 101, 99, 102], [100, 99], [100, 100], [0, 1]):
            with self.subTest(trace=trace):
                entries, ctx, _ = self.setup_capture(trace)
                enabled = gc.isenabled()
                with self.assertRaisesRegex(RuntimeError, "interval"):
                    meter.measure(entries, "cuda")
                ctx.__exit__.assert_called_once()
                self.assertEqual(gc.isenabled(), enabled)

    def test_no_cpu_fallback(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            meter.measure([lambda _: None] * 4, "cpu")
