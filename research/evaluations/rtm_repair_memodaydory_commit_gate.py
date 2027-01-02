"""Apply a per-pair trust decision to Flow's single layer-42 relation read."""

import torch
from rtm_repair_memodaydory_flow_model import Flow

MODES = ("learned", "scalar", "average", "proxy", "reverse", "full", "erase")


class GatedFlow(Flow):
    """Trust (+1), invert (-1) or silence (0) each adjacent pair's relation."""

    _gate_actions = None
    _gate_seen = False

    def layer(self, x, j, cond=None):
        actions = self._gate_actions
        if j != 42 or actions is None:
            return super().layer(x, j, cond)
        intervene = self._flow_request
        if not callable(intervene) or self._gate_seen:
            raise RuntimeError("Expected exactly one layer-42 intervention")

        def adjust(out):
            # Recall has captured the original endpoints now. Flow must read
            # the adjusted trace before computing either the write or the exit.
            if self._gate_seen or self._recall_trace is None:
                raise RuntimeError("Missing or repeated relation read")
            h, delta, raw, gate = self._recall_trace

            def apply(value):
                signed = torch.where((actions < 0) & (value != 0), -value, value)
                return torch.where(actions == 0, 0.0, signed)

            self._recall_trace = h, delta, apply(raw), apply(gate)
            self._gate_seen = True
            intervene(out)

        self._flow_request = adjust
        try:
            return super().layer(x, j, cond)
        finally:
            self._flow_request = intervene

    @torch.no_grad()
    def gated(self, ids, loc, heads, mode, actions):
        """Return the normal Flow log with adjusted raw, gate and soft fields."""
        if self._gate_actions is not None or self._gate_seen:
            raise RuntimeError("Overlapping gated requests")
        if (
            not isinstance(mode, str)
            or mode not in MODES
            or not isinstance(actions, torch.Tensor)
            or actions.device.type != "cpu"
            or actions.layout != torch.strided
            or actions.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
            or actions.shape != (4,)
            or ((actions < -1) | (actions > 1)).any()
        ):
            raise ValueError(
                "Expected a supported mode and four signed CPU actions in {-1,0,1}"
            )
        self._gate_actions = actions.clone()
        try:
            log = super().flow(ids, loc, heads, mode)
            if not self._gate_seen:
                raise RuntimeError("Flow missed the gated intervention")
            return log
        finally:
            self._gate_actions = None
            self._gate_seen = False
