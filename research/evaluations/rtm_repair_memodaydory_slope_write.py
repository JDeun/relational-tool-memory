"""Full Dory continuation with one learned layer-42 direction or a scalar control."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bridge_model import Bridge, _polarity

MODES = ("learned", "reverse", "zero", "average", "proxy", "vote", "plain")


class Writer(Bridge):
    """Keep all eight rows alive, including independently confident endpoints."""

    _writer_request = None
    _writer_trace = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if j != 42 or self._writer_request is None:
            return out
        if self._writer_trace is not None or self._recall_trace is None:
            raise RuntimeError("Expected one pre-write layer-42 trace")
        theta, vector, mode = self._writer_request
        h, _, _, gate = self._recall_trace
        unit = F.normalize(h, dim=1, eps=1e-12)
        orientation = unit @ theta[:-1] + theta[-1]
        polarity = _polarity(orientation, gate, gate != 0)
        lengths = h.norm(dim=1)
        budget = 0.05 * torch.minimum(lengths[::2], lengths[1::2]) * gate.abs()
        amplitude = budget.repeat_interleave(2) * polarity
        if not torch.isfinite(orientation).all() or not torch.isfinite(amplitude).all():
            raise ArithmeticError("Invalid orientation or amplitude")

        delta = torch.zeros_like(h)
        if mode in ("learned", "reverse"):
            # Reverse only the actual intervention. Preserve the signed amplitude
            # and pre-write evidence for a matched comparison.
            sign = 1 if mode == "learned" else -1
            active = (amplitude != 0).nonzero().flatten()
            if len(active):
                delta[active] = sign * amplitude[active, None] * vector
                if not torch.isfinite(delta).all():
                    raise ArithmeticError("Nonfinite endpoint write")
                out[active, self._marks[active, 0]] += delta[active]
        self._writer_trace = delta, orientation, amplitude, polarity, unit
        return out

    @torch.no_grad()
    def write(self, ids, loc, relation, theta, vector, direct, mean, mode):
        """Return final, h42, delta, raw, gate, tail, orientation and amplitude.

        Tail is the actual unadjusted Yes-minus-No margin on this trajectory.
        No additional pass or endpoint transfer is performed.
        """
        if (
            self._writer_request is not None
            or self._writer_trace is not None
            or self._bridge_request is not None
            or self._bridge_trace is not None
            or self._recall_request is not None
            or self._recall_trace is not None
            or self._active
            or self._marks is not None
        ):
            raise RuntimeError("Overlapping writer requests")
        reference = self.w["model.embed_tokens.weight"]
        d = reference.shape[1]
        if (
            not isinstance(mode, str)
            or mode not in MODES
            or torch.is_autocast_enabled("cpu")
            or any(
                not isinstance(t, torch.Tensor)
                or t.device.type != "cpu"
                or t.layout != torch.strided
                or t.dtype != torch.long
                for t in (ids, loc)
            )
            or any(
                not isinstance(t, torch.Tensor)
                or t.device.type != "cpu"
                or t.layout != torch.strided
                or t.dtype != reference.dtype
                or t.shape != expected
                or not torch.isfinite(t).all()
                for t, expected in (
                    (relation, (2 * d + 2,)),
                    (theta, (d + 1,)),
                    (vector, (d,)),
                    (direct, (d,)),
                    (mean, ()),
                )
            )
            or abs(float(vector.double().norm()) - 1) > 1e-5
        ):
            raise ValueError(
                "Expected a valid mode, CPU inputs and finite matching heads with unit direction"
            )
        weight = torch.zeros_like(relation) if mode == "zero" else relation
        try:
            self._writer_request = theta, vector, mode
            # Recall's direct mode obtains the common relation without editing h.
            # Its first output is contrast-adjusted. Only the last is the tail.
            _, h, _, raw, gate, tail = self.recall(ids, loc, weight, "direct")
            if self._writer_trace is None:
                raise RuntimeError("Missing endpoint intervention")
            delta, orientation, amplitude, polarity, unit = self._writer_trace
            if mode == "average":
                change = amplitude * mean
            elif mode == "proxy":
                change = amplitude * (unit @ direct)
            elif mode == "vote":
                change = 0.4 * gate.abs().repeat_interleave(2) * polarity
            else:
                change = None
            if change is None:
                final = tail.clone()
            else:
                # Even adding zero can change the sign bit of a zero margin.
                final = torch.where(change != 0, tail + change, tail)
            if not torch.isfinite(final).all():
                raise ArithmeticError("Invalid adjusted margin")
            return final, h, delta, raw, gate, tail, orientation, amplitude
        finally:
            self._writer_request = self._writer_trace = None
