"""Stage and dispatcher attribution for the eager CPU LiveStorage trace."""

from numbers import Integral

import torch
from rtm_repair_memodaydory_seam_trace import LiveStorage


def _results(value):
    """Yield storage size and shape without saving tensor or storage references."""
    if isinstance(value, torch.Tensor):
        yield value.untyped_storage().nbytes(), tuple(value.shape)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _results(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _results(item)


class Located(LiveStorage):
    """Record the first strict local maximum at each touched stage.

    The size and shape describe the largest returned tensor storage at that
    operation, including aliases. They do not represent incremental allocation.
    An inherited peak is a live-byte floor at entry, without a result tensor.
    The scope and exclusions of LiveStorage are unchanged.
    """

    def _reset(self):
        super()._reset()
        self._stage = -1
        self._records = {}

    def set_stage(self, j):
        """Begin or revisit a stage without changing the independent span marker."""
        if not self._active:
            raise RuntimeError("Stage changes require an active trace")
        if not isinstance(j, Integral) or isinstance(j, bool) or not -1 <= j <= 52:
            raise ValueError("Expected a stage index from -1 through 52")
        self._stage = int(j)
        floor = self.current()
        old = self._records.get(self._stage)
        if old is None or floor > old[0]:
            self._records[self._stage] = (floor, "inherited", None, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self._stage not in self._records:
            self.set_stage(self._stage)
        result = super().__torch_dispatch__(func, types, args, kwargs)
        # Use the exact simultaneous-live sample already taken by LiveStorage.
        # Resampling after return could miss a transient input or output.
        live = self._bytes
        if live > self._records[self._stage][0]:
            size, shape = max(_results(result), key=lambda x: x[0], default=(0, None))
            self._records[self._stage] = (live, str(func), shape, size)
        return result

    def rows(self):
        """Return detached JSON records in stage order, including inherited ties."""
        return [
            {
                "stage": stage,
                "peak": peak,
                "op": op,
                "shape": None if shape is None else list(shape),
                "bytes": size,
            }
            for stage, (peak, op, shape, size) in sorted(self._records.items())
        ]
