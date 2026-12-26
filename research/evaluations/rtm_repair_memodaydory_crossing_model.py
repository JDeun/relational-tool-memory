"""Two compact exits with a single layer-42 write or matched readout controls."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_cascade_exit import decide
from rtm_repair_memodaydory_cascade_model import Cascade
from rtm_repair_memodaydory_crossing_policy import MODES, plan


class _Trajectory:
    """Keep all decisions in original row order despite two live-batch cuts."""

    def __init__(self, shared, weight, theta, mode, end):
        self.shared, self.weight, self.theta, self.mode = shared, weight, theta, mode
        self.seam = mode == "bypass" and 42 < end <= 46
        self.step = self.multiplier = None
        self.h42 = None
        self.bits = torch.zeros(8, dtype=torch.bool, device="cpu")
        self.transfer = torch.zeros_like(self.bits)
        self.exits = torch.full((8,), -1, dtype=torch.long, device="cpu")
        self.used = theta.new_zeros(8)
        self.signal = theta.new_zeros(8)

    def start(self, h, probe):
        if self.h42 is not None:
            raise RuntimeError("Repeated crossing read")
        self.h42 = h
        self.gate, self.delta, self.shadow, self.shift = plan(
            h, probe, self.shared, self.weight, self.theta, self.mode
        )
        if any(
            not isinstance(t, torch.Tensor)
            or t.shape != shape
            or t.device != h.device
            or t.layout != torch.strided
            or t.dtype != h.dtype
            or not torch.isfinite(t).all()
            for t, shape in (
                (self.gate, (4,)),
                (self.delta, h.shape),
                (self.shadow, h.shape),
                (self.shift, (8,)),
            )
        ):
            raise ValueError("Invalid crossing plan")

    def update(self, rows, states, j):
        if self.h42 is None or (self.exits[rows] != -1).any():
            raise RuntimeError("Missing crossing state or duplicate decision")
        if j == 46 and self.mode == "bypass":
            offset = self.shadow[rows]
            if self.seam:
                if (
                    self.step is None
                    or self.multiplier is None
                    or self.step.shape != offset.shape
                ):
                    raise RuntimeError("Missing recurrent seam factors")
                offset = offset * self.step * self.multiplier
            # Read only. The original states continue to layer 47.
            states = states + offset
        if j == 51:
            score = states
        else:
            score = (
                F.normalize(states, dim=-1, eps=1e-12) @ self.theta[:-1]
                + self.theta[-1]
            )
        if self.mode == "direct" and j != 42:
            score = score + self.shift[rows]
        bits, done, sent, used = decide(
            rows, score, self.gate, adjust=False, final=j == 51
        )
        if j == 46:
            self.signal[rows] = used
        finished = rows[done]
        self.bits[finished] = bits[done]
        self.exits[finished] = j
        self.transfer[finished] = sent[done]
        self.used[finished] = used[done]
        return ~done


class Crossing(Cascade):
    """Reuse Cascade's one-loop path, compact row IDs and unadjusted tail."""

    def linear(self, name, x):
        out = super().linear(name, x)
        trail = self._plan
        if isinstance(trail, _Trajectory) and trail.seam:
            # At the seam the stored endpoints are already restricted to
            # survivors of 42 but have not yet been narrowed at 46.
            if name == "model.state_update.proj":
                projection = out[core.positions(self._marks)[:2]]
                scale = F.softplus(self.w["model.state_update.base_alpha_raw"])
                trail.step = torch.sigmoid(projection) * scale
            elif name == "model.loop_seam.exit_gate":
                trail.multiplier = out + 1.0
        return out

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        trail = self._plan
        if j == 42 and isinstance(trail, _Trajectory):
            if self._recall_trace is None:
                raise RuntimeError("Missing pre-write endpoints")
            h = self._recall_trace[0]
            trail.start(h, self._probe(h))
            active = trail.delta.ne(0).any(dim=-1)
            if active.any():
                rows = active.nonzero().flatten()
                out[rows, self._marks[rows, 0]] += trail.delta[rows]
        return out

    @torch.no_grad()
    def crossing(self, ids, loc, shared, weight, theta, mode):
        """Return bits, exits, transfers, own readouts, gates, actual edits,
        original shadows, scalar shifts, 46 signals and unmodified h42.
        """
        if (
            self._plan is not None
            or self._active
            or self._marks is not None
            or self._recall_request is not None
            or self._recall_trace is not None
        ):
            raise RuntimeError("Reentrant crossing read")
        ref = self.w["model.embed_tokens.weight"]
        d = ref.shape[1]
        if (
            not isinstance(mode, str)
            or mode not in MODES
            or any(
                not isinstance(t, torch.Tensor)
                or t.device.type != "cpu"
                or t.layout != torch.strided
                or t.dtype != dtype
                for t, dtype in (
                    (ids, torch.long),
                    (loc, torch.long),
                    (shared, torch.bool),
                    (weight, ref.dtype),
                    (theta, ref.dtype),
                )
            )
            or ids.ndim != 2
            or len(ids) != 8
            or loc.shape != (8, 3)
            or shared.shape != (4,)
            or weight.shape != (2 * d + 2,)
            or theta.shape != (d + 1,)
            or not torch.isfinite(weight).all()
            or not torch.isfinite(theta).all()
        ):
            raise ValueError(
                "Expected eight CPU sequences, four shared flags, finite heads and a crossing mode"
            )

        trail = _Trajectory(shared, weight, theta, mode, self.end)

        def select(h):
            if not torch.equal(h, trail.h42):
                raise RuntimeError("Changed pre-write crossing endpoints")
            return trail.update(torch.arange(8, device="cpu"), h, 42)

        self._plan = trail
        try:
            remaining, margins = self.suffix(ids, loc, None, "base", select)
            if len(remaining):
                trail.update(remaining, margins, 51)
            if (trail.exits < 0).any():
                raise RuntimeError("Incomplete crossing read")
            return (
                trail.bits,
                trail.exits,
                trail.transfer,
                trail.used,
                trail.gate,
                trail.delta,
                trail.shadow,
                trail.shift,
                trail.signal,
                trail.h42,
            )
        finally:
            self._plan = None
