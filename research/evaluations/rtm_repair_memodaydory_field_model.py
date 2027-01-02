"""One physical Dory write informed by two successive endpoint observations."""

import torch
from rtm_repair_memodaydory_cut_model import Cut


class Field(Cut):
    """Observe an earlier endpoint but apply the only write at source."""

    _field_at = None
    _field_h = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if j == self._field_at:
            if self._field_h is not None or self._source_seen or len(out) != 8:
                raise RuntimeError("Unexpected order of endpoint reads")
            # Advanced indexing detaches this small copy from the live batch.
            h = out[torch.arange(8, device="cpu"), self._marks[:, 0]]
            if not torch.isfinite(h).all():
                raise ArithmeticError("Nonfinite earlier endpoint")
            self._field_h = h
        return out

    @torch.no_grad()
    def field(self, ids, loc, earlier, source, exit_layer, writer, select):
        """Return original indices and margins only for rows kept by select.

        writer(earlier_h, source_h) has private [8,d] copies, both before any
        intervention. Its optional additive displacement enters the live state
        at source. select(exit_layer, h) sees the actual later layer output.
        """
        if (
            self._field_at is not None
            or self._field_h is not None
            or self._cut_request is not None
        ):
            raise RuntimeError("Overlapping two-site read")
        if (
            type(earlier) is not int
            or type(source) is not int
            or not 0 <= earlier < source
            or (writer is not None and not callable(writer))
        ):
            raise ValueError("Expected an earlier physical site and optional writer")

        def apply(j, h):
            previous, self._field_h = self._field_h, None
            if j != source or previous is None or previous.shape != h.shape:
                raise RuntimeError("Missing or inconsistent earlier endpoint")
            return None if writer is None else writer(previous, h)

        self._field_at = earlier
        try:
            return self.cut(ids, loc, source, exit_layer, apply, select)
        finally:
            self._field_at = self._field_h = None
