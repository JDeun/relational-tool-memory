"""Opt-in CPU suffix timing and cumulative Linux process RSS checkpoints."""

from array import array
from collections import OrderedDict
from contextlib import nullcontext
from time import perf_counter_ns

from rtm_repair_memodaydory_suffix_model import Suffix
from rtm_repair_memodaydory_suffix_rss import PHASES as RSS_PHASES
from rtm_repair_memodaydory_suffix_rss import _linux_sampler

PHASES = (*RSS_PHASES, "returned")


class _Trace:
    """Record only scalar measurements while hidden states are live."""

    __slots__ = ("clock", "previous", "read", "values")

    def __init__(self, read, clock):
        self.read = read
        self.clock = clock
        self.values = array("Q", [0]) * (4 * len(PHASES))
        self.previous = -1

    def mark(self, label, rows):
        now = self.clock()
        resident, peak = self.read()
        if (
            type(now) is not int
            or not 0 <= now < 2**64
            or type(resident) is not int
            or not 0 < resident < 2**64
            or type(peak) is not int
            or not 0 < peak < 2**64
        ):
            raise ValueError(
                "Expected a nonnegative integer clock and positive integer RSS bytes"
            )
        i = PHASES.index(label) * 4
        prev = self.previous
        if i <= prev:
            raise RuntimeError("Out-of-order suffix checkpoint")
        if prev >= 0 and (now < self.values[prev + 1] or peak < self.values[prev + 3]):
            raise ValueError("Clock or cumulative peak decreased")
        self.values[i] = rows
        self.values[i + 1] = now
        self.values[i + 2] = resident
        self.values[i + 3] = peak
        self.previous = i

    def report(self):
        start = self.values[1]
        result = OrderedDict()
        for i, phase in enumerate(PHASES):
            rows, stamp, current, peak = self.values[4 * i : 4 * i + 4]
            if current:
                result[phase] = {
                    "rows": rows,
                    "ns": stamp - start,
                    "rss": current,
                    "peak": peak,
                }
        return result


class PhaseSuffix(Suffix):
    """Use phase() to instrument a suffix pass. Ordinary suffix calls are unchanged."""

    _phase_trace = None

    def _checkpoint(self, label, rows):
        if self._phase_trace is not None:
            self._phase_trace.mark(label, rows)

    def phase(self, ids, loc, weight, mode, select, *, sample=None, clock=None):
        """Return keep, margins and visited phases in order, through cleanup.

        Each ns is elapsed from baseline, including earlier sampling overhead.
        rss is current bytes and peak is the cumulative process high-water mark,
        which can predate baseline. No rows means no tail. Gathering is recorded
        only when the pass actually copies a subset of rows.
        """
        if (
            self._phase_trace is not None
            or self._recall_request is not None
            or self._active
        ):
            raise RuntimeError("Reentrant suffix phase read")
        timer = perf_counter_ns if clock is None else clock
        if not callable(timer) or (sample is not None and not callable(sample)):
            raise ValueError("Expected callable clock and memory sampler")
        with _linux_sampler() if sample is None else nullcontext(sample) as read:
            trace = _Trace(read, timer)
            self._phase_trace = trace
            try:
                trace.mark("baseline", 8)
                keep, margins = self.suffix(ids, loc, weight, mode, select)
                trace.mark("returned", len(keep))
            finally:
                self._phase_trace = None
        return keep, margins, trace.report()
