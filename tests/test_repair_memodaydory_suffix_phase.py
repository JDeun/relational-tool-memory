"""Synthetic suffix checkpoint tests with scripted byte counters and clocks."""

import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_suffix_phase as phase
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class SuffixPhase(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def setup_reader(self, end):
        _, plain, w = readers(torch.float32, end)
        return (
            plain,
            phase.PhaseSuffix(plain.c, plain.w),
            (self.ids, self.loc, w, "learned"),
        )

    def test_phases_and_results_across_both_recurrent_exit_positions(self):
        for end in (42, 43):
            plain, net, args = self.setup_reader(end)
            for count in range(9):
                with self.subTest(end=end, count=count):

                    def select(_, count=count):
                        return torch.arange(8) >= 8 - count

                    expected = plain.suffix(*args, select)
                    active = []

                    def read(net=net, active=active):
                        active.append(net._marks is not None)
                        return 100 - len(active), 120 + len(active) // 2

                    ticks = iter(1000 + i * i for i in range(7))
                    keep, margins, report = net.phase(
                        *args, select, sample=read, clock=ticks.__next__
                    )
                    torch.testing.assert_close(
                        (keep, margins), expected, rtol=0, atol=0
                    )
                    labels = ["baseline", "before42", "after42", "selected"]
                    if 0 < count < 8:
                        labels.append("gathered")
                    if count:
                        labels.append("tail")
                    labels.append("returned")
                    self.assertEqual(list(report), labels)
                    self.assertEqual(
                        active, [False] + [True] * (len(labels) - 2) + [False]
                    )
                    for i, entry in enumerate(report.values()):
                        self.assertEqual(
                            entry,
                            {
                                "rows": 8 if i < 3 else count,
                                "ns": i * i,
                                "rss": 99 - i,
                                "peak": 120 + (i + 1) // 2,
                            },
                        )
                    self.assertIsNone(net._phase_trace)

    def test_plain_no_sampling_and_default_sources_mocked(self):
        plain, net, args = self.setup_reader(6)

        def select(_):
            return torch.tensor([1, -1, 1, 0])

        sample = Mock(return_value=(40, 50))
        with (
            patch.object(
                phase, "_linux_sampler", return_value=nullcontext(sample)
            ) as provider,
            patch.object(
                phase, "perf_counter_ns", side_effect=range(0, 70, 10)
            ) as clock,
        ):
            expected = net.suffix(*args, select)
            provider.assert_not_called()
            clock.assert_not_called()
            keep, margins, report = net.phase(*args, select)
            provider.assert_called_once()
            self.assertEqual(sample.call_count, 7)
            self.assertEqual(report["returned"]["ns"], 60)
            torch.testing.assert_close((keep, margins), expected, rtol=0, atol=0)
            torch.testing.assert_close(
                expected, plain.suffix(*args, select), rtol=0, atol=0
            )

    def test_malformed_samples_clock_and_recovery(self):
        plain, net, args = self.setup_reader(43)

        def select(_):
            return torch.arange(8) == 2

        for sample, clock in (
            (1, lambda: 0),
            (lambda: (10, 12), False),
            (lambda: (10.0, 12), lambda: 0),
            (lambda: (10, 0), lambda: 0),
            (lambda: (10, 12), lambda: -1),
            (lambda: (10, 12), lambda: True),
            (lambda: (10, 12), iter([20, 19]).__next__),
            (iter([(10, 12), (10, 11)]).__next__, lambda: 0),
        ):
            with self.assertRaises(ValueError):
                net.phase(*args, select, sample=sample, clock=clock)
            self.assertIsNone(net._phase_trace)
            self.assertIsNone(net._marks)
        with self.assertRaises(ValueError):
            net.phase(
                *args,
                lambda _: torch.zeros(5, dtype=torch.bool),
                sample=lambda: (10, 12),
                clock=lambda: 0,
            )
        broken = Mock(side_effect=[(10, 12)] * 4 + [OSError("failed")])
        with self.assertRaisesRegex(OSError, "failed"):
            net.phase(*args, select, sample=broken, clock=lambda: 0)
        with self.assertRaisesRegex(RuntimeError, "Reentrant"):
            net.phase(
                *args,
                lambda _: net.phase(*args, select),
                sample=lambda: (10, 12),
                clock=lambda: 0,
            )
        for field in (
            "_phase_trace",
            "_marks",
            "_encoded",
            "_recall_trace",
            "_recall_request",
        ):
            self.assertIsNone(getattr(net, field))
        self.assertFalse(net._active)
        keep, margins, _ = net.phase(
            *args, select, sample=lambda: (10, 12), clock=lambda: 0
        )
        torch.testing.assert_close(
            (keep, margins), plain.suffix(*args, select), rtol=0, atol=0
        )
