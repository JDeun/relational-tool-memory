"""Smooth weak layer-42 writes with the original hard transfer criterion."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bridge_model import _polarity
from rtm_repair_memodaydory_shadow_model import DIRECT, Shadow, route
from rtm_repair_memodaydory_shadow_scalar import projected

MODES = ("learned", "scalar", "average", "proxy", "reverse", "erase", "hard", "full")


class Flow(Shadow):
    """Use weak evidence for the displacement only, never for transfer."""

    _flow_request = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if j == 42 and self._flow_request is not None:
            self._flow_request(out)
        return out

    @torch.no_grad()
    def flow(self, ids, loc, heads, mode):
        """Return the Shadow trace plus the four signed displacement gates."""
        if (
            not isinstance(mode, str)
            or mode not in MODES
            or self._watch
            or self._active
            or any(
                field is not None
                for field in (
                    self._flow_request,
                    self._post,
                    self._writer_request,
                    self._writer_trace,
                    self._bridge_request,
                    self._bridge_trace,
                    self._recall_request,
                    self._recall_trace,
                    self._marks,
                )
            )
        ):
            raise ValueError("Expected one independent flow request")
        if mode == "hard":
            log = super().compare(ids, loc, heads, "learned")
            log["soft"] = log["gate"].clone()
            return log

        relation, theta, vector, direct, mean = heads
        ref = self.w["model.embed_tokens.weight"]
        d = ref.shape[1]
        if (
            torch.is_autocast_enabled("cpu")
            or any(
                not isinstance(t, torch.Tensor)
                or t.layout != torch.strided
                or t.shape != shape
                or t.dtype != ref.dtype
                or t.device.type != "cpu"
                or not torch.isfinite(t).all()
                for t, shape in zip(
                    heads, ((2 * d + 2,), (d + 1,), (d,), (d,), ()), strict=True
                )
            )
            or abs(float(vector.double().norm()) - 1) > 1e-5
        ):
            raise ValueError("Invalid heads")
        weight = torch.zeros_like(relation) if mode == "erase" else relation
        log = {}

        def intervene(out):
            if log or self._recall_trace is None:
                raise RuntimeError("Expected one layer-42 read")
            h, _, raw, gate = self._recall_trace
            soft = torch.where(raw.abs() >= 0.25, gate, 4 * raw * raw.abs())
            unit = F.normalize(h, dim=1, eps=1e-12)
            pre = unit @ theta[:-1] + theta[-1]
            polarity = _polarity(pre, soft, soft != 0)
            lengths = h.norm(dim=1)
            budget = 0.05 * torch.minimum(lengths[::2], lengths[1::2]) * soft.abs()
            a = budget.repeat_interleave(2) * polarity
            if not torch.isfinite(pre).all() or not torch.isfinite(a).all():
                raise ArithmeticError("Nonfinite flow read")

            delta = torch.zeros_like(h)
            last = self._marks[:, 0]
            if mode not in DIRECT:
                rows = (a != 0).nonzero().flatten()
                sign = -1 if mode == "reverse" else 1
                if len(rows):
                    delta[rows] = sign * a[rows, None] * vector
                    out[rows, last[rows]] += delta[rows]
            # Only gather the eight endpoints. The continuation already owns out.
            post = out[torch.arange(8), last]
            score = (
                projected(h, a, vector, theta)
                if mode in DIRECT
                else F.normalize(post, dim=1, eps=1e-12) @ theta[:-1] + theta[-1]
            )
            bits, strong, sent = route(score, raw)
            if mode == "full":
                strong.zero_()
                sent.zero_()
            change = torch.zeros_like(score)
            if mode == "average":
                change = a * mean
            elif mode == "proxy":
                change = a * (unit @ direct)
            if not torch.isfinite(change).all():
                raise ArithmeticError("Nonfinite flow adjustment")
            log.update(
                h=h,
                post=post,
                delta=delta,
                pre=pre,
                amplitude=a,
                raw=raw,
                gate=gate,
                soft=soft,
                score=score,
                strong=strong,
                sent=sent,
                bits=bits,
                change=change,
                pending=~(strong | sent),
            )

        def select(h):
            if not log or not torch.equal(h, log["h"]):
                raise RuntimeError("Inconsistent endpoint read")
            return log["pending"]

        try:
            self._flow_request = intervene
            keep, values = self.suffix(ids, loc, weight, "direct", select)
            pending = log["pending"]
            if not torch.equal(keep, pending.nonzero().flatten()):
                raise RuntimeError("Changed row order")
            tail = log["score"].new_zeros(8)
            tail[keep] = values
            change = log["change"]
            final = torch.where(pending & (change != 0), tail + change, tail)
            if not torch.isfinite(final).all():
                raise ArithmeticError("Nonfinite tail")
            log["bits"][keep] = final[keep] > 0
            log.update(tail=tail, final=final)
            return log
        finally:
            self._flow_request = None
