"""Use two pre-existing source choices as one finite contrast within a question."""

from math import log

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_route import Routed


def _peer(x):
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def gate(scores):
    if (
        scores.ndim != 1
        or not len(scores)
        or len(scores) % 2
        or scores.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Expected pairs of finite margins")
    gap = (scores - _peer(scores)).abs()
    return gap / (gap + log(3.0))


def amplify(scores):
    return scores + 0.5 * gate(scores) * (scores - _peer(scores))


def correction(state, probe, policy):
    if (
        state.ndim != 2
        or len(state) != len(probe)
        or state.dtype != probe.dtype
        or state.device != probe.device
        or not torch.isfinite(state).all()
        or policy not in ("gated", "always", "reverse")
    ):
        raise ValueError("Expected one state per probe and a known policy")
    coef = gate(probe)
    if policy == "always":
        coef = torch.ones_like(coef)
    norm = state.norm(dim=1)
    cap = 0.05 * torch.minimum(norm, _peer(norm))
    diff = 0.5 * (state - _peer(state))
    length = diff.norm(dim=1)
    clipped = diff * (cap / length.clamp_min(1e-30)).clamp(max=1)[:, None]
    delta = coef[:, None] * clipped
    if policy == "reverse":
        delta = -delta
    written = delta.norm(dim=1)
    fraction = written / cap.clamp_min(1e-30)
    diag = torch.stack([probe, coef, cap, length, written, fraction], 1)
    if (
        not torch.isfinite(diag).all()
        or (fraction > 1.00001).any()
        or not torch.equal(delta, -_peer(delta))
    ):
        raise ArithmeticError("Invalid paired update")
    return delta, diag


class Contrast(Routed):
    _edit = None
    _audit = None
    _unedited = None

    def _probe(self, state):
        a, b = core.YN
        w = self.w["lm_head.weight"]
        return (self.norm(state) * self.w["model.norm_f.weight"]) @ (w[a] - w[b])

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._edit is None:
            return out
        layer, policy, direct = self._edit
        if j == layer:
            if self._audit is not None:
                raise RuntimeError("Only one source intervention is permitted")
            loc = core.positions(self._marks)[:2]
            state = out[loc]
            self._audit = correction(state, self._probe(state), policy)
            if not direct:
                out[loc] += self._audit[0]
        if (
            direct
            and j + 1 == len(self.c["layer_types"])
            and self.end < len(self.c["layer_types"])
        ):
            self._unedited = out[core.positions(self._marks)[:2]]
        return out

    @torch.no_grad()
    def contrast(self, tokens, marks, layer, policy, direct=False):
        if self._edit is not None or self._routing is not None:
            raise RuntimeError("Reentrant paired update")
        if (
            type(layer) is not int
            or not 0 <= layer < len(self.c["layer_types"])
            or type(direct) is not bool
        ):
            raise ValueError("Bad layer or direct flag")
        try:
            ids = self.prepare(tokens, marks)
            if (
                not torch.equal(marks[::2, 1:], marks[1::2, 1:].flip(1))
                or (self.prefix <= marks[::2, 1:].amax(1)).any()
            ):
                raise ValueError(
                    "Expected identical reports and opposite source selections"
                )
            self._edit = (layer, policy, direct)
            loc = core.positions(marks)
            x = self.encode(ids)

            def save(tail):
                self._unedited = tail[loc[:2]]
                return tail

            no_suffix = self.end == len(self.c["layer_types"])
            z = self.finish(x, 1, after=save if direct and no_suffix else None)
            if self._audit is None or (direct and self._unedited is None):
                raise RuntimeError("Incomplete pair capture")
            delta, diag = self._audit
            scores = (
                self._probe(self._unedited + delta)
                if direct
                else core.margin(self, z, loc)
            )
            if not torch.isfinite(scores).all():
                raise ArithmeticError("Invalid margin")
            return scores, delta, diag
        finally:
            self._edit = self._audit = self._unedited = None
            self._clear()
