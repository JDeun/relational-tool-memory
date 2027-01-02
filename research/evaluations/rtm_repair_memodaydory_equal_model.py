"""Contract isolated endpoint pairs on a shared measurement at layer 42."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_contrast_model import correction
from rtm_repair_memodaydory_holdback_model import Holdback

POLICIES = ("immediate", "late", "plain", "readout", "tailPlain", "tailBound")


class Equal(Holdback):
    """Reuse isolated and deferred reads with a pair-specific signed gate."""

    _equal_rows = None

    def layer(self, x, j, cond=None):
        rows = self._equal_rows
        if rows is None or j != 42:
            return super().layer(x, j, cond)

        edit = self._edit
        if edit is None or edit[:2] != (42, "gated"):
            raise RuntimeError("Missing layer-42 pair probe")
        # Defer even an immediate write until the unmodified h42 is captured.
        self._edit = (42, "gated", True)
        try:
            out = super().layer(x, j, cond)
        finally:
            self._edit = edit
        pos = core.positions(self._marks)[:2]
        if self._held is None:
            self._h42 = out[pos]
        delta, diag = self._audit
        if rows.any():
            # A zero probe gap can still have a nonzero half-difference.
            # Reclip only complete shared pairs, without dividing by their gate.
            clipped, shared_diag = correction(self._h42[rows], diag[rows, 0], "always")
            shared_diag[:, 1] = -1
            delta[rows] = -clipped
            diag[rows] = shared_diag
        if not edit[2]:
            out[pos] += delta
        return out

    @torch.no_grad()
    def equal(self, ids, loc, policy, w, shared):
        """Return scores, signed write, diagnostics and original layer-42 states."""
        if (
            self._equal_rows is not None
            or self._held is not None
            or self._active
            or self._agreement is not None
            or self._edit is not None
            or self._routing is not None
        ):
            raise RuntimeError("Reentrant equal read")
        if (
            not isinstance(policy, str)
            or policy not in POLICIES
            or self.LAYER != 42
            or len(self.c["layer_types"]) != 52
            or self.start > 42
            or self.end > 50
            or not isinstance(shared, torch.Tensor)
            or shared.device.type != "cpu"
            or shared.layout != torch.strided
            or shared.dtype != torch.bool
            or shared.shape != (4,)
        ):
            raise ValueError("Expected a 52-layer equal path and four CPU pair flags")
        try:
            self._equal_rows = shared.repeat_interleave(2)
            if policy in ("late", "tailPlain", "tailBound"):
                return self.holdback(ids, loc, policy, w)
            mode = "gated" if policy == "immediate" else policy
            result = self.isolate(ids, loc, mode, w)
            if self._h42 is None:
                raise RuntimeError("Missing original layer-42 states")
            return *result, self._h42
        finally:
            self._equal_rows = self._h42 = None
