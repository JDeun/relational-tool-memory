"""Compare directional layer-42 writes with matched transfer and scalar controls."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_recall_model import _adjust, _write
from rtm_repair_memodaydory_relay_model import _early
from rtm_repair_memodaydory_suffix_phase import PhaseSuffix

MODES = (
    "plain",
    "learned",
    "reverse",
    "direct",
    "contrast",
    "orientation",
    "zero",
    "legacy",
)


def _polarity(orientation, gate, eligible):
    same = torch.ones_like(gate)
    s = torch.where(gate < 0, same, -same)
    vote = (orientation[::2] + s * orientation[1::2]).sign()
    first = torch.where(eligible, vote, 0.0)
    return torch.stack((first, s * first), dim=1).flatten()


class Bridge(PhaseSuffix):
    """Resolve strong endpoints once and compare interventions on both-weak pairs."""

    _bridge_request = None
    _bridge_trace = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if j != 42 or self._bridge_request is None:
            return out
        if self._bridge_trace is not None or self._recall_trace is None:
            raise RuntimeError("Expected one pre-write layer-42 read")
        theta, mode = self._bridge_request
        h42, delta, raw, gate = self._recall_trace
        bits, strong, sent, orientation, _ = _early(
            h42, theta, raw, mode != "orientation"
        )
        eligible = ~strong.reshape(4, 2).any(dim=1) & (gate != 0)
        polarity = None
        if mode in ("learned", "reverse", "direct"):
            polarity = _polarity(orientation, gate, eligible)
        if mode in ("learned", "reverse"):
            radius = h42.norm(dim=1)
            budget = 0.05 * torch.minimum(radius[::2], radius[1::2]) * gate.abs()
            direction = F.normalize(theta[:-1], dim=0, eps=1e-12)
            delta = (budget.repeat_interleave(2) * polarity)[:, None] * direction
            if mode == "reverse":
                delta = -delta
        elif mode == "legacy":
            delta = _write(h42, torch.where(eligible, gate, 0.0))

        if mode in ("learned", "reverse", "legacy"):
            if not torch.isfinite(delta).all():
                raise ArithmeticError("Invalid directional edit")
            active = delta.ne(0).any(dim=1)
            if active.any():
                rows = active.nonzero().flatten()
                out[rows, self._marks[rows, 0]] += delta[rows]
        # Advanced indexing in Recall saved the original h42 before this edit.
        self._bridge_trace = (
            bits,
            strong,
            sent,
            orientation,
            raw,
            gate,
            h42,
            delta,
            polarity,
        )
        return out

    @torch.no_grad()
    def bridge(self, ids, loc, relation, theta, mode, *, profile=False):
        """Return bits, strong, sent, orientation, raw, gate, h42, planned edit,
        unadjusted tail, adjusted tail and optional suffix phase diagnostics.

        Both tails retain original row order with zero at every early exit.
        Profiling ends at suffix return, before scalar adjustment and assembly.
        """
        if (
            self._bridge_request is not None
            or self._bridge_trace is not None
            or self._recall_request is not None
            or self._phase_trace is not None
            or self._marks is not None
            or self._active
        ):
            raise RuntimeError("Reentrant bridge read")
        embedding = self.w["model.embed_tokens.weight"]
        width = embedding.shape[1]
        if (
            type(profile) is not bool
            or not isinstance(mode, str)
            or mode not in MODES
            or any(
                not isinstance(v, torch.Tensor)
                or v.layout != torch.strided
                or v.device.type != "cpu"
                or v.dtype != embedding.dtype
                or v.shape != (n,)
                or not torch.isfinite(v).all()
                for v, n in ((relation, 2 * width + 2), (theta, width + 1))
            )
            or any(
                not isinstance(v, torch.Tensor)
                or v.layout != torch.strided
                or v.device.type != "cpu"
                or v.dtype != torch.long
                for v in (ids, loc)
            )
            or loc.shape != (8, 3)
        ):
            raise ValueError(
                "Expected a bridge mode, two finite CPU vectors and isolated token rows"
            )

        def select(h):
            trace = self._bridge_trace
            if trace is None or not torch.equal(h, trace[6]):
                raise RuntimeError("Inconsistent bridge endpoint capture")
            return ~(trace[1] | trace[2])

        weight = torch.zeros_like(relation) if mode == "zero" else relation
        args = ids, loc, weight, "direct", select
        try:
            self._bridge_request = theta, mode
            if profile:
                keep, margins, report = self.phase(*args)
            else:
                keep, margins = self.suffix(*args)
                report = None
            bits, strong, sent, orientation, raw, gate, h42, delta, polarity = (
                self._bridge_trace
            )
            pending = ~(strong | sent)
            if not torch.equal(keep, pending.nonzero().flatten()):
                raise RuntimeError("Unexpected suffix survivors")

            tail = orientation.new_zeros(8)
            tail[keep] = margins
            final = tail.clone()
            if mode == "direct":
                change = 0.4 * gate.abs().repeat_interleave(2) * polarity
                final = torch.where(polarity != 0, tail + change, tail)
            elif mode == "contrast":
                # Pair by original IDs. Adjacent survivors may be unrelated.
                complete = pending.reshape(4, 2).all(dim=1)
                if complete.any():
                    values = tail.reshape(4, 2)[complete].flatten()
                    adjusted = _adjust(values, gate[complete])
                    final.reshape(4, 2)[complete] = adjusted.reshape(-1, 2)
            if not torch.isfinite(final).all():
                raise ArithmeticError("Nonfinite bridge margins")
            bits[keep] = final[keep] > 0
            return (
                bits,
                strong,
                sent,
                orientation,
                raw,
                gate,
                h42,
                delta,
                tail,
                final,
                report,
            )
        finally:
            self._bridge_request = self._bridge_trace = None
