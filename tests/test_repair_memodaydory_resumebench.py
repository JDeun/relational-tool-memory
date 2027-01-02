"""Exercise GDP timing with fake kernels, clocks and memory readings only."""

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
    import rtm_repair_memodaydory_resumebench as bench


@unittest.skipIf(torch is None, "requires torch")
class ResumeBench(unittest.TestCase):
    def test_mock_process_order_lifetimes_and_canonical_columns(self):
        for method, length in (("dense", 16), ("sparse", 64), ("transport", 16)):
            with self.subTest(method=method, length=length):
                self.fake_process(method, length)

    def fake_process(self, method, length):
        events = []
        indices = (0, length // 2, length - 1)
        last_cache = last_state = None
        peaks = iter((1111, 1234))
        # The simulated elapsed time is the operation's serial number.
        clock = iter(
            tick for i in range(1, 15 * 7 + 1) for tick in (1000 * i, 1001 * i)
        )

        class Values(torch.Tensor):
            def __getitem__(self, key):
                events.append(("select", key))
                return super().__getitem__(key)

        inputs = tuple(torch.zeros(1, length + 3) for _ in range(5))
        values = torch.zeros(1, length, 3, 4, 64).as_subclass(Values)

        def sample(seed, dtype, size, *, bench):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(
                (seed, dtype, size, bench), (979920, torch.float32, length, True)
            )
            events.append("sample")
            return inputs, values

        def build(xs, name):
            nonlocal last_cache
            self.assertIs(xs, inputs)
            self.assertEqual(name, method)
            if last_cache is not None:
                self.assertIsNone(last_cache())
            events.append("build")
            cache = (torch.ones(5), torch.ones(2, dtype=torch.int64))
            last_cache = weakref.ref(cache[0])
            return cache

        def edit(cache, index, replacement):
            nonlocal last_state
            self.assertIs(last_cache(), cache[0])
            if last_state is not None:
                self.assertIsNone(last_state())
            if replacement is not None:
                self.assertEqual(replacement.shape, (1, 3, 4, 64))
                self.assertEqual(replacement.storage_offset(), index * 3 * 4 * 64)
            events.append(("edit", index, replacement is not None))
            state = torch.zeros(1, 4, 64, 64)
            last_state = weakref.ref(state)
            return state

        def tick():
            events.append("tick")
            return next(clock)

        def peak():
            events.append("peak")
            return next(peaks)

        validate = bench._validate

        def checked(x):
            events.append("check")
            validate(x)

        fake = SimpleNamespace(sample=sample, build=build, edit=edit)
        with (
            patch.dict(sys.modules, {"rtm_repair_memodaydory_resume": fake}),
            patch.object(torch, "set_num_threads") as threads,
            patch.object(torch, "get_num_threads", return_value=1),
            patch.object(bench, "perf_counter_ns", tick),
            patch.object(bench, "_peak_bytes", peak),
            patch.object(bench, "_validate", checked),
            patch.object(bench.platform, "platform", return_value="mock-platform"),
            redirect_stdout(StringIO()) as out,
        ):
            bench.main([method, str(length)])
            threads.assert_called_once_with(1)
        self.assertIsNone(last_state())
        self.assertIsNone(last_cache())

        expected = ["sample", "peak"]
        cases = [(i, replace) for i in indices for replace in (False, True)]
        for trial in range(-1, 15):
            ticks = [] if trial == -1 else ["tick"]
            shift = 0 if trial == -1 else trial % 6
            expected.extend([*ticks, "build", *ticks])
            for i, replace in cases[shift:] + cases[:shift]:
                expected.extend(ticks)
                if replace:
                    expected.append(("select", (slice(None), i)))
                expected.extend([("edit", i, replace), *ticks, "check"])
        self.assertEqual(events, [*expected, "peak"])
        self.assertEqual(
            json.loads(out.getvalue()),
            {
                "method": method,
                "length": length,
                "buildNs": [7 * t + 1 for t in range(15)],
                "editNs": [
                    [7 * t + 2 + (j - t) % 6 for j in range(6)] for t in range(15)
                ],
                "prePeakBytes": 1111,
                "peakBytes": 1234,
                "growthBytes": 123,
                "inputBytes": 4 * (5 * (length + 3) + length * 3 * 4 * 64),
                "cacheBytes": 5 * 4 + 2 * 8,
                "outputBytes": 4 * 4 * 64 * 64,
                "platform": "mock-platform",
                "threads": 1,
                "python": bench.platform.python_version(),
                "torch": str(torch.__version__),
            },
        )

    def test_bad_states_or_cache(self):
        state = torch.zeros(1, 4, 64, 64)
        bad = state.clone()
        bad[0, 0, 0, 0] = float("inf")
        for output in (bad, state.double(), state[0], state[:, :3], None):
            with self.assertRaises(ValueError):
                bench._validate(output)
        for cache in ((), (None,), (state.to("meta"),)):
            with self.assertRaises(ValueError):
                bench._bytes(cache)

    def test_bad_inputs_never_reach_timing(self):
        fake = SimpleNamespace(
            sample=lambda *a, **kw: ((torch.zeros(1, 16),) * 5, torch.zeros(2)),
            build=lambda *a: self.fail("Unexpected build"),
            edit=lambda *a: self.fail("Unexpected edit"),
        )
        with (
            patch.dict(sys.modules, {"rtm_repair_memodaydory_resume": fake}),
            patch.object(torch, "set_num_threads"),
            patch.object(bench, "perf_counter_ns") as clock,
            self.assertRaises(ValueError),
        ):
            bench.benchmark("dense", 16)
        clock.assert_not_called()

    def test_invalid_cli(self):
        with patch.object(bench, "benchmark") as run, redirect_stderr(StringIO()):
            for args in ([], ["naive", "16"], ["dense", "32"], ["sparse", "64", "16"]):
                with self.assertRaises(SystemExit):
                    bench.main(args)
            run.assert_not_called()
