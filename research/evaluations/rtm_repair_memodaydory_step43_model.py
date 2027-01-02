"""Dispatch the positionwise block after 42 by reading endpoints first."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bridge_model import _polarity
from rtm_repair_memodaydory_row_model import PackedLast
from rtm_repair_memodaydory_shadow_model import route
from rtm_repair_memodaydory_shadow_scalar import projected

MODES = (
    "write43",
    "virtual43",
    "proxy43",
    "plain43",
    "reverse43",
    "erase43",
    "write42",
    "direct42",
)
WRITES = ("write43", "reverse43", "write42")


def _read(h, theta):
    value = F.normalize(h, dim=1, eps=1e-12) @ theta[:-1] + theta[-1]
    if not torch.isfinite(value).all():
        raise ArithmeticError("Nonfinite endpoint")
    return value


class Step43(PackedLast):
    """Isolated one-loop inference, after the seam, with private endpoints."""

    _step_request = None

    def _mlp43(self, x, cond):
        if x.ndim != 2 or not len(x) or cond is None:
            raise ValueError("Empty or unconditioned MLP")
        u, scale, path = self._inputs_at(43, x, cond)
        up = self.linear(path + "up_proj", u)
        return x + scale * self.linear(path + "down_proj", up.relu_().square_())

    def layer(self, x, j, cond=None):
        if self._step_request is not None and j == 43:
            return self._step_request[1](x, cond)
        result = super().layer(x, j, cond)
        if self._step_request is not None and j == 42:
            self._step_request[0](result, cond)
        return result

    @torch.no_grad()
    def step43(self, ids, loc, heads, mode):
        if (
            self._step_request is not None
            or self._active
            or self._marks is not None
            or any(
                v is not None
                for v in (
                    self._recall_request,
                    self._writer_request,
                    self._bridge_request,
                )
            )
            or self.end > 42
            or len(self.c["layer_types"]) != 52
            or self.c["layer_types"][43] != "mlp"
            or not isinstance(mode, str)
            or mode not in MODES
            or torch.is_autocast_enabled("cpu")
        ):
            raise ValueError("Expected one post-seam request with a block-43 MLP")
        relation, theta, vector, direct, _mean = heads
        ref = self.w["model.embed_tokens.weight"]
        d = ref.shape[1]
        if (
            any(
                not isinstance(t, torch.Tensor)
                or t.dtype != ref.dtype
                or t.layout != torch.strided
                or t.device.type != "cpu"
                or t.shape != shape
                or not torch.isfinite(t).all()
                for t, shape in zip(
                    heads, ((2 * d + 2,), (d + 1,), (d,), (d,), ()), strict=True
                )
            )
            or abs(float(vector.double().norm()) - 1) > 1e-5
        ):
            raise ValueError("Expected finite matched heads and a unit direction")

        log = {}
        calls = []

        def apply(rows, cond):
            calls.append(len(rows))
            return self._mlp43(rows, cond)

        def decide(out, cond):
            if log or self._recall_trace is None:
                raise RuntimeError("Unexpected layer 42")
            h, _, raw, gate = self._recall_trace
            pre = _read(h, theta)
            soft = torch.where(raw.abs() >= 0.25, gate, 4 * raw * raw.abs())
            norms = h.norm(dim=1)
            budget = 0.05 * torch.minimum(norms[::2], norms[1::2]) * soft.abs()
            a = budget.repeat_interleave(2) * _polarity(pre, soft, soft != 0)
            delta = torch.zeros_like(h)
            if mode in WRITES:
                sign = -1 if mode == "reverse43" else 1
                rows = (a != 0).nonzero().flatten()
                delta[rows] = sign * a[rows, None] * vector
                out[rows, self._marks[rows, 0]] += delta[rows]
            post = out[torch.arange(8), self._marks[:, 0]]
            score = (
                _read(post, theta) if mode in WRITES else projected(h, a, vector, theta)
            )
            bits, strong, sent = route(score, raw)
            first = ~(strong | sent)
            preview = torch.zeros_like(h)
            score43 = torch.zeros_like(score)
            strong43 = torch.zeros_like(first)
            sent43 = torch.zeros_like(first)
            reuse = torch.zeros_like(first)
            if mode.endswith("43") and first.any():
                proposal = post[first]
                if mode in ("virtual43", "proxy43"):
                    # Temporary endpoint only. The real continuation keeps h.
                    proposal = proposal + a[first, None] * vector
                preview[first] = apply(proposal, cond)
                score43[first] = _read(preview[first], theta)
                decision, strong43, sent43 = route(score43, raw)
                # A zero placeholder cannot vote, including via the other row.
                sent43 &= first
                stopped = strong43 | sent43
                bits[stopped] = decision[stopped]
                reuse[first] = (proposal == post[first]).all(dim=1)
            pending = first & ~(strong43 | sent43)
            reuse &= pending
            log.update(
                h42=h,
                raw=raw,
                amplitude=a,
                delta=delta,
                post=post,
                score=score,
                bits=bits,
                strong=strong,
                sent=sent,
                first=first,
                preview=preview,
                score43=score43,
                strong43=strong43,
                sent43=sent43,
                pending=pending,
                reuse=reuse,
            )

        def decide_keep(h):
            if not log or not torch.equal(h, log["h42"]):
                raise RuntimeError("Wrong pre-write read")
            return log["pending"]

        def complete(x, cond):
            # The compact map owns one unique position per retained endpoint.
            # Compute the complement of the reusable set once, including
            # shared prefixes but excluding padding, then restore order.
            keep = log["pending"].nonzero().flatten()
            if len(keep) != len(x) or not len(keep):
                raise RuntimeError("Invalid continuation")
            cache = log["reuse"][keep]
            last = self._marks[:, 0]
            ends = self.expand[torch.arange(len(keep)), last]
            if not torch.equal(
                self.gather[ends], torch.arange(len(keep)) * x.shape[1] + last
            ):
                raise RuntimeError("Missing private endpoint")
            unique = x.new_empty((len(self.gather), d))
            needed = torch.ones(len(unique), dtype=torch.bool)
            needed[ends[cache]] = False
            unique[ends[cache]] = log["preview"][keep[cache]]
            if needed.any():
                other = x.flatten(0, 1).index_select(0, self.gather[needed])
                unique[needed] = apply(other, cond)
            return self._lean_dense(unique)

        try:
            self._step_request = (decide, complete)
            weight = torch.zeros_like(relation) if mode == "erase43" else relation
            keep, values = self.suffix(ids, loc, weight, "direct", decide_keep)
            if not torch.equal(keep, log["pending"].nonzero().flatten()):
                raise RuntimeError("Lost row identity")
            tail = ref.new_zeros(8)
            tail[keep] = values
            final = tail.clone()
            if mode == "proxy43":
                change = log["amplitude"] * (
                    F.normalize(log["h42"], dim=1, eps=1e-12) @ direct
                )
                final[keep] += change[keep]
            if not torch.isfinite(final).all():
                raise ArithmeticError("Nonfinite margin")
            log["bits"][keep] = final[keep] > 0
            log.update(
                tail=tail,
                final=final,
                projections=torch.tensor(sum(calls)),
                launches=torch.tensor(len(calls)),
            )
            return log
        finally:
            self._step_request = None
