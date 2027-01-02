"""Opt-in RSS checkpoint semantics on tiny CPU readers with fake samples."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_suffix_rss as rss
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class SuffixRSS(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def setup_reader(self, end):
        _, plain, w = readers(torch.float32, end)
        return (
            plain,
            rss.DiagnosticSuffix(plain.c, plain.w),
            (self.ids, self.loc, w, "learned"),
        )

    def test_partial_both_cut_positions_and_same_answers(self):
        for end in (42, 43):
            plain, net, args = self.setup_reader(end)
            events = []
            measures = iter(
                [(100, 110), (120, 130), (115, 130), (118, 130), (98, 145), (97, 145)]
            )
            layer = net.layer

            def sample(events=events, measures=measures):
                events.append("sample")
                return next(measures)

            def observe(x, j, cond=None, layer=layer, events=events):
                if j in (41, 42, 43, 51):
                    events.append((j, len(x)))
                return layer(x, j, cond)

            def select(_, events=events):
                events.append("select")
                return torch.tensor([1, -1, 1, 0])

            with patch.object(net, "layer", observe):
                keep, scores, report = net.suffix_rss(*args, select, sample=sample)
            self.assertEqual(
                events,
                [
                    "sample",
                    (41, 8),
                    "sample",
                    (42, 8),
                    "sample",
                    "select",
                    "sample",
                    "sample",
                    (43, 5),
                    (51, 5),
                    "sample",
                ],
            )
            torch.testing.assert_close(
                (keep, scores), plain.suffix(*args, select), rtol=0, atol=0
            )
            self.assertEqual(tuple(report), rss.PHASES)
            self.assertEqual(keep.tolist(), [1, 2, 3, 5, 6])
            for phase, entry in report.items():
                self.assertTrue(all(type(v) is int for v in entry.values()))
                if phase in ("baseline", "before42", "after42"):
                    self.assertEqual((entry["rows"], entry["mask"]), (8, 255))
                else:
                    self.assertEqual((entry["rows"], entry["mask"]), (5, 0b01101110))
                    self.assertEqual(entry["valid"], int((self.loc[keep, 0] + 1).sum()))
                    self.assertEqual(entry["unique"], net.n_unique)
            self.assertEqual(report["baseline"]["valid"], 0)
            self.assertEqual(report["gathered"]["width"], int(self.loc[:, 0].max()) + 1)
            self.assertEqual(
                [r["peak"] for r in report.values()], [110, 130, 130, 130, 145, 145]
            )
            self.assertEqual(
                [r["rss"] for r in report.values()], [100, 120, 115, 118, 98, 97]
            )
            self.assertIsNone(net._rss_session)

    def test_absent_gather_or_tail_and_inactive_sampler(self):
        plain, net, args = self.setup_reader(6)
        with patch.object(rss, "_linux_sampler", side_effect=AssertionError):
            for active in (True, False):

                def select(_, active=active):
                    return torch.full((8,), active, dtype=torch.bool)

                expected = plain.suffix(*args, select)
                torch.testing.assert_close(
                    net.suffix(*args, select), expected, rtol=0, atol=0
                )
                sample = Mock(return_value=(123, 150))
                keep, scores, report = net.suffix_rss(*args, select, sample=sample)
                torch.testing.assert_close((keep, scores), expected, rtol=0, atol=0)
                self.assertNotIn("gathered", report)
                self.assertEqual("tail" in report, active)
                self.assertEqual(sample.call_count, 4 + int(active))
                self.assertEqual(report["selected"]["rows"], 8 if active else 0)
                self.assertEqual(report["selected"]["mask"], 255 if active else 0)
                if not active:
                    self.assertEqual(report["selected"]["width"], 0)
                    self.assertEqual(report["selected"]["unique"], 0)

    def test_sampler_failure_reentry_and_reuse(self):
        plain, net, args = self.setup_reader(43)

        def select(_):
            return torch.arange(8) == 3

        with self.assertRaisesRegex(RuntimeError, "Reentrant"):
            net.suffix_rss(*args, select, sample=lambda: net.suffix_rss(*args, select))
        failing = Mock(side_effect=[(100, 120)] * 3 + [OSError("probe failed")])
        with self.assertRaisesRegex(OSError, "probe failed"):
            net.suffix_rss(*args, select, sample=failing)
        self.assertIsNone(net._rss_session)
        self.assertIsNone(net._marks)
        self.assertIsNone(net._recall_trace)
        self.assertFalse(net._active)
        with self.assertRaisesRegex(ValueError, "decreased"):
            net.suffix_rss(
                *args, select, sample=Mock(side_effect=[(50, 100)] + [(50, 99)] * 5)
            )
        with self.assertRaises(ValueError):
            net.suffix_rss(*args, select, sample=lambda: (1.5, 2))
        keep, scores, _ = net.suffix_rss(*args, select, sample=lambda: (100, 110))
        torch.testing.assert_close(
            (keep, scores), plain.suffix(*args, select), rtol=0, atol=0
        )

    def test_linux_units_and_fd_closed_on_error_without_real_proc(self):
        fake = Mock(O_RDONLY=0)
        fake.sysconf.return_value = 65536
        fake.open.return_value = 13
        fake.pread.side_effect = [b"100 3 0 0 0 0 0", OSError("read failed")]
        usage = Mock(return_value=SimpleNamespace(ru_maxrss=225))
        with (
            patch.object(rss, "sys", SimpleNamespace(platform="linux")),
            patch.object(rss, "os", fake),
            patch.object(rss.resource, "getrusage", usage),
            self.assertRaisesRegex(OSError, "read failed"),
            rss._linux_sampler() as read,
        ):
            self.assertEqual(read(), (3 * 65536, 225 * 1024))
            read()
        usage.assert_called_once_with(rss.resource.RUSAGE_SELF)
        fake.close.assert_called_once_with(13)
        with (
            patch.object(rss, "sys", SimpleNamespace(platform="darwin")),
            self.assertRaisesRegex(RuntimeError, "Linux"),
            rss._linux_sampler(),
        ):
            self.fail("Expected non-Linux live sampling to be disabled")
