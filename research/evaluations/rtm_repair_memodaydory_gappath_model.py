"""Apply a single paired, bias-free endpoint write before Dory recurrence."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_gap_model import paired_gap
from rtm_repair_memodaydory_toggle_model import Toggle


class GapPath(Toggle):
    """Use the plain layer-42 path with an optional opposed input shift."""

    _gap_request = None
    _gap_trace = None

    def finish(self, original, loops, state=None, after=None):
        if self._gap_request is not None:
            if (
                self._gap_trace is not None
                or self._marks is None
                or self._enabled_rows is not None
                or state is not original
                or loops != 1
            ):
                raise RuntimeError("Expected a single unmodified input state")
            params, enable, mode, reverse = self._gap_request
            pos = core.positions(self._marks)[:2]
            xend = original[pos]
            step, gap, cap = paired_gap(xend, params, mode)
            active = enable.repeat_interleave(2)[:, None]
            planned = step * active
            if reverse:
                planned = -planned
            state = original.clone()
            state[pos] = torch.where(active, xend + planned, xend)
            # Retain the actual endpoints separately to audit addition rounding.
            post = state[pos]
            early = post - xend
            if not torch.isfinite(early).all():
                raise ArithmeticError("Nonfinite initial gap write")
            self._gap_trace = early, xend, gap, cap, planned, post
        return super().finish(original, loops, state, after)

    @torch.no_grad()
    def gap_path(self, ids, loc, params, shared, enable, mode, reverse=False):
        """Return Equal outputs, actual shift, input, gap, cap, plan and shifted input."""
        if (
            self._gap_request is not None
            or self._gap_trace is not None
            or self._enabled_rows is not None
        ):
            raise RuntimeError("Reentrant paired gap read")
        d = self.w["model.embed_tokens.weight"].shape[1]
        if (
            not isinstance(params, tuple)
            or len(params) != 3
            or any(not isinstance(p, torch.Tensor) for p in params)
            or params[0].shape != (d + 1, 4)
            or params[1].shape != (4, d)
            or params[2].shape != (1,)
            or not isinstance(enable, torch.Tensor)
            or enable.device.type != "cpu"
            or enable.layout != torch.strided
            or enable.dtype != torch.bool
            or enable.shape != (4,)
            or not isinstance(mode, str)
            or mode not in ("soft", "unit", "half")
            or type(reverse) is not bool
        ):
            raise ValueError(
                "Expected an internal rank-four map, four CPU flags and a gap mode"
            )
        try:
            self._gap_request = params, enable, mode, reverse
            result = self.equal(ids, loc, "plain", None, shared)
            if self._gap_trace is None:
                raise RuntimeError("Missing initial gap write")
            return *result, *self._gap_trace
        finally:
            self._gap_request = self._gap_trace = None
