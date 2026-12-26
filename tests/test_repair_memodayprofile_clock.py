"""Exercise matched timings without accessing CUDA or trial data."""

import gc
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import rtm_repair_memodayprofile_clock as clock


class TestClock(unittest.TestCase):
    def setUp(self):
        self.plan = np.array(
            [[2, 3, 1, 0], [1, 0, 2, 3], [0, 1, 3, 2], [3, 2, 0, 1]], dtype=np.int64
        )
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)

    def test_cpu_warmup_and_reused_output_buffer(self):
        gc.enable()
        calls = []
        buffer = np.empty(2, dtype=np.int8)

        def reader(i, arm):
            self.assertFalse(gc.isenabled())
            calls.append((i, arm))
            buffer[:] = i, arm
            return buffer

        arms = [lambda i, j=j: reader(i, j) for j in range(4)]
        times, pred = clock.measure(arms, self.plan, device="cpu")
        self.assertTrue(gc.isenabled())
        self.assertEqual(
            calls, [(i, a) for i, row in enumerate(self.plan) for a in row] * 2
        )
        self.assertEqual(times.shape, (4, 4, 4))
        self.assertEqual(times.dtype, np.float64)
        self.assertTrue(np.isfinite(times).all() and (times >= 0).all())
        np.testing.assert_array_equal(times[..., 2:], 0)
        np.testing.assert_array_equal(
            pred, np.indices((4, 4)).transpose(1, 2, 0), strict=True
        )

    def test_mock_cuda_synchronization_and_memory(self):
        cuda = Mock()
        events = []
        ns = [0]

        def synchronize(device):
            ns[0] += 1_000_000

        cuda.synchronize.side_effect = synchronize
        cuda.memory_allocated.side_effect = [100, 200, 300, 400]
        cuda.max_memory_allocated.side_effect = [110, 203, 307, 400]

        def reader(i, arm):
            self.assertEqual(i, 0)
            events.append(arm)
            ns[0] += arm * 1_000_000
            return np.array([arm], dtype=np.uint8)

        arms = [lambda i, j=j: reader(i, j) for j in range(4)]
        with (
            patch.object(clock, "_cuda", return_value=cuda),
            patch.object(clock, "time") as timers,
        ):
            timers.monotonic_ns.side_effect = lambda: ns[0]
            timers.process_time_ns.side_effect = lambda: ns[0] // 2
            times, pred = clock.measure(arms, self.plan[:1], "cuda:2", warmups=0)
        self.assertEqual(events, [2, 3, 1, 0])
        self.assertEqual(
            cuda.mock_calls,
            [
                call.synchronize("cuda:2"),
                call.reset_peak_memory_stats("cuda:2"),
                call.memory_allocated("cuda:2"),
                call.synchronize("cuda:2"),
                call.max_memory_allocated("cuda:2"),
            ]
            * 4,
        )
        # Timed work includes the trailing synchronization but not the leading one.
        np.testing.assert_array_equal(
            times[0],
            [
                [1, 0.5, 0, 400],
                [2, 1, 7, 307],
                [3, 1.5, 10, 110],
                [4, 2, 3, 203],
            ],
        )
        np.testing.assert_array_equal(pred[0, :, 0], np.arange(4))

    def test_restores_gc_on_failure(self):
        def fail(i):
            self.assertFalse(gc.isenabled())
            raise RuntimeError("failed reader")

        for enabled in (False, True):
            for warmups in (0, 1):
                if enabled:
                    gc.enable()
                else:
                    gc.disable()
                with self.assertRaisesRegex(RuntimeError, "failed reader"):
                    clock.measure([fail] * 4, self.plan, "cpu", warmups)
                self.assertEqual(gc.isenabled(), enabled)

    def test_invalid_order_or_batch(self):
        def good(i):
            return np.array([1, 2])

        for bad in (
            self.plan[:, :3],
            np.zeros_like(self.plan),
            self.plan.astype(float),
        ):
            with self.assertRaises(ValueError):
                clock.measure([good] * 4, bad, "cpu")
        for bad in (
            np.array([0]),
            np.array([1, 8]),
            np.array([-1, 1]),
            np.array([1.0, 2.0]),
            np.array([[1, 2]]),
            [1, 2],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                clock.measure(
                    [lambda i, v=bad: v, good, good, good], self.plan, "cpu", 0
                )
        with self.assertRaises(ValueError):
            clock.measure([good] * 4, self.plan, "cpu", 5)
