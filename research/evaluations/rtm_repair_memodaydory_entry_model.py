"""Select unfinished rows inside the input block, before Dory's first loop."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_seam_model import Remat, remat_exit


class Entry(Remat):
    """One optional physical exit in the input block or the existing suffix."""

    @torch.no_grad()
    def cut(self, ids, loc, source, exit_layer, write, select):
        """Use Cut's endpoint callbacks and retain only the selected margins."""
        if type(exit_layer) is not int or exit_layer >= 14:
            return super().cut(ids, loc, source, exit_layer, write, select)
        if (
            self._cut_request is not None
            or self._writer_request is not None
            or self._bridge_request is not None
            or self._phase_trace is not None
        ):
            raise RuntimeError("Overlapping cut request")
        if (
            self.start != 14
            or type(source) is not int
            or not 0 <= source < exit_layer
            or (write is not None and not callable(write))
            or not callable(select)
            or torch.is_autocast_enabled("cpu")
            or any(
                not isinstance(t, torch.Tensor)
                or t.layout != torch.strided
                or t.device.type != "cpu"
                or t.dtype != torch.long
                for t in (ids, loc)
            )
        ):
            raise ValueError("Expected ordered input sites and CPU rows")
        self._cut_request = source, exit_layer, write
        try:
            return self.suffix(ids, loc, None, "base", select)
        finally:
            self._cut_request = None
            self._source_seen = False

    @torch.no_grad()
    def encode(self, ids):
        if self._cut_request is None or self._cut_request[1] >= self.start:
            return super().encode(ids)
        # Stop the paired encode exactly at the cutoff. Suffix validates the
        # complete shared prefix here, before any owners can be discarded.
        if (
            ids is not self._ids
            or self._snapshot is None
            or self._encoded is not None
            or self._active
            or not torch.equal(ids, self._snapshot[0])
            or not torch.equal(self._marks, self._snapshot[1])
        ):
            raise ValueError("Expected single-use prepared rows")
        self._active = True
        try:
            x = F.embedding(ids, self.w["model.embed_tokens.weight"])
            for j in range(self._cut_request[1] + 1):
                x = self.layer(x, j)
            self._encoded = x
            return x
        finally:
            self._active = False

    def _one_loop(self, select):
        if self._cut_request is None or self._cut_request[1] >= self.start:
            return super()._one_loop(select)
        exit_layer = self._cut_request[1]
        state, self._encoded = self._encoded, None
        keep = self._select_at(state, exit_layer, select)
        if not len(keep):
            return keep, None
        if len(keep) < 8:
            state = state.index_select(0, keep)

        # Finish the surviving input rows without loop conditioning. Their
        # resulting encodings supply both operands of the one-repeat seam.
        for j in range(exit_layer + 1, self.start):
            state = self.layer(state, j)
        cond = self.conditions(1)[0]
        x = state + state
        for j in range(self.start, 52):
            if j == self.end:
                x = remat_exit(self, x, state, cond)
                del state
            x = self.layer(x, j, cond)
        return keep, self.norm(x) * self.w["model.norm_f.weight"]
