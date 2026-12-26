"""Write once at a physical Dory layer, then optionally narrow a later suffix."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_row_model import PackedLast


class Cut(PackedLast):
    """One repeat, retaining original indices for each row still undecided."""

    _cut_request = None
    _source_seen = False

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._cut_request is None or j != self._cut_request[0]:
            return out
        if self._source_seen or len(out) != 8:
            raise RuntimeError("Missing or repeated source rows")
        self._source_seen = True
        write = self._cut_request[2]
        if write is None:
            return out

        # These last tokens cannot belong to the shared projection prefix.
        # Advanced indexing isolates callbacks from the live sequence.
        pos = torch.arange(8, device="cpu"), self._marks[:, 0]
        h = out[pos]
        if not torch.isfinite(h).all():
            raise ArithmeticError("Nonfinite source endpoint")
        delta = write(j, h.clone())
        if delta is None:
            return out
        if (
            not isinstance(delta, torch.Tensor)
            or delta.layout != torch.strided
            or delta.device != h.device
            or delta.dtype != h.dtype
            or delta.shape != h.shape
            or not torch.isfinite(delta).all()
        ):
            raise ValueError("Expected a finite additive update matching the endpoints")
        if delta.any():
            moved = torch.where(delta != 0, h + delta, h)
            if not torch.isfinite(moved).all():
                raise ArithmeticError("Nonfinite updated endpoint")
            # Dory.layer returns a fresh residual output. Replace only its
            # endpoints, without retaining another copy of the entire batch.
            out[pos] = moved
        return out

    def _select_at(self, x, j, select):
        if not self._source_seen:
            raise RuntimeError("No source layer before selection")

        def decide(h):
            if not torch.isfinite(h).all():
                raise ArithmeticError("Nonfinite exit endpoint")
            mask = select(j, h)
            if (
                not isinstance(mask, torch.Tensor)
                or mask.device.type != "cpu"
                or mask.layout != torch.strided
                or mask.dtype != torch.bool
                or mask.shape != (8,)
            ):
                raise ValueError("Expected eight CPU booleans")
            return mask

        # Reuse the prefix remapping and snapshot checks from Suffix._retain.
        # It copies the first trace entry into the selector. Restore the passive
        # read even for early cuts so 42 can still run on a smaller batch.
        saved = self._recall_trace
        try:
            self._recall_trace = (x[torch.arange(8, device="cpu"), self._marks[:, 0]],)
            return self._retain(decide)
        finally:
            self._recall_trace = saved

    def _one_loop(self, select):
        if self._cut_request is None:
            return super()._one_loop(select)
        exit_layer = self._cut_request[1]
        state, self._encoded = self._encoded, None
        cond = self.conditions(1)[0]
        combined = state + state
        x = combined
        for j in range(self.start, 52):
            if j == self.end:
                scale = F.softplus(self.w["model.state_update.base_alpha_raw"])
                step = (
                    torch.sigmoid(self.linear("model.state_update.proj", combined))
                    * scale
                )
                proposal = state + step * (x - state)
                x = state + (self.linear("model.loop_seam.exit_gate", cond) + 1.0) * (
                    proposal - state
                )
                del state, combined, step, proposal
            x = self.layer(x, j, cond)
            if j == exit_layer:
                keep = self._select_at(x, j, select)
                if not len(keep):
                    return keep, None
                if len(keep) < 8:
                    x = x.index_select(0, keep)
                    if j < self.end:
                        # The recurrent exit depends on both original operands.
                        state = state.index_select(0, keep)
                        combined = combined.index_select(0, keep)
        return keep, self.norm(x) * self.w["model.norm_f.weight"]

    @torch.no_grad()
    def cut(self, ids, loc, source, exit_layer, write, select):
        """Return original row numbers and their final Yes-minus-No margins.

        write(source, h) returns an additive [8,d] displacement or None.
        select(exit_layer, h) returns the eight rows to continue as a bool mask.
        Both callbacks see private copies immediately after the named layer.
        In particular, a cut at the final recurrent layer precedes exit gating.
        """
        if (
            self._cut_request is not None
            or self._writer_request is not None
            or self._bridge_request is not None
            or self._phase_trace is not None
        ):
            raise RuntimeError("Overlapping cut request")
        if (
            type(source) is not int
            or type(exit_layer) is not int
            or not 0 <= source < exit_layer
            or not max(14, self.start) <= exit_layer <= 49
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
            raise ValueError("Expected CPU rows, ordered physical sites and callbacks")
        self._cut_request = source, exit_layer, write
        try:
            return self.suffix(ids, loc, None, "base", select)
        finally:
            self._cut_request = None
            self._source_seen = False
