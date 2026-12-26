"""Optional Linux RSS diagnostics for one suffix pass in a fresh worker.

Current resident bytes are an approximate snapshot. Peak bytes are cumulative
for the process, including work before this read and the probes themselves.
An unchanged peak supplies no estimate of a later phase's local peak.
"""

import os
import resource
import sys
from array import array
from contextlib import contextmanager, nullcontext

from rtm_repair_memodaydory_suffix_model import Suffix

PHASES = ("baseline", "before42", "after42", "selected", "gathered", "tail")
FIELDS = ("rss", "peak", "rows", "width", "valid", "unique")


@contextmanager
def _linux_sampler():
    if sys.platform != "linux":
        raise RuntimeError("Live suffix RSS diagnostics require Linux")
    page = os.sysconf("SC_PAGE_SIZE")
    fd = os.open("/proc/self/statm", os.O_RDONLY)
    try:

        def sample():
            resident = int(os.pread(fd, 512, 0).split()[1]) * page
            high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            return resident, high

        yield sample
    finally:
        os.close(fd)


class RSSMixin:
    """Opt in with suffix_rss; inherited suffix and recall perform no sampling."""

    _rss_session = None

    def _checkpoint(self, label, rows):
        session = self._rss_session
        if session is None:
            return
        read, values = session
        current, peak = read()
        if type(current) is not int or type(peak) is not int or min(current, peak) <= 0:
            raise ValueError("Expected positive integer RSS and cumulative peak bytes")
        i = PHASES.index(label) * len(FIELDS)
        if values[i]:
            raise RuntimeError("Repeated suffix checkpoint")
        values[i] = current
        values[i + 1] = peak
        values[i + 2] = rows
        # At selection these are the new projection map's logical counts.
        # The dense state tensors have not yet been gathered.
        if label != "baseline" and rows:
            values[i + 3] = self.n_trimmed // rows
            values[i + 4] = self.n_valid
            values[i + 5] = self.n_unique

    def suffix_rss(self, ids, loc, weight, mode, select, *, sample=None):
        """Return keep, scores and visited checkpoints in execution order.

        For synthetic checks, sample() can supply (resident, cumulative peak)
        in bytes. Skipped gather or tail phases are absent. The row bitmask
        uses original indices. Baseline precedes preparation of the row map.
        """
        if (
            self._rss_session is not None
            or self._recall_request is not None
            or self._active
        ):
            raise RuntimeError("Reentrant suffix diagnostic")
        values = array("Q", [0]) * (len(PHASES) * len(FIELDS))
        with _linux_sampler() if sample is None else nullcontext(sample) as read:
            self._rss_session = read, values
            try:
                self._checkpoint("baseline", 8)
                keep, scores = self.suffix(ids, loc, weight, mode, select)
            finally:
                self._rss_session = None

        # Allocate structured output only after the last measurement. No
        # checkpoint keeps references to hidden states or projection maps.
        mask = sum(1 << i for i in keep.tolist())
        report = {}
        last = 0
        for index, label in enumerate(PHASES):
            start = index * len(FIELDS)
            if values[start]:
                row = dict(
                    zip(FIELDS, values[start : start + len(FIELDS)], strict=True)
                )
                if row["peak"] < last:
                    raise ValueError("Cumulative peak RSS decreased")
                last = row["peak"]
                row["mask"] = (
                    255 if label in ("baseline", "before42", "after42") else mask
                )
                report[label] = row
        return keep, scores, report


class DiagnosticSuffix(RSSMixin, Suffix):
    """Suffix with an explicitly requested memory diagnostic entry point."""
