"""One causal correction at the source-selection token of the first loop GDP."""

import math
from time import perf_counter_ns

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_compact import Compact
from rtm_repair_memodaydory_delta import correction
from rtm_repair_memodaydory_inner import Edit, factors
from rtm_repair_memodaydory_model import unit
from rtm_repair_memodaydory_pair import apply as standard
from rtm_repair_memodaydory_pair import enhance

ARMS = (
    "base",
    "ridge_directX",
    "ridge_directZ",
    "ridge_strongX",
    "ridge_rtm",
    "raw",
    "once",
    "repeat",
    "last",
    "retain",
    "reverse",
    "hybrid",
)


def retain(q, log_g, when, last, u, w, only_last):
    """Keep one delta through time decay only. Read either all valid rows or the last."""
    n, d = u.shape[1:]
    i = torch.arange(len(q))
    clock = log_g.cumsum(1)
    initial = clock[i, when]
    if only_last:
        query = unit(q[i, last]).repeat_interleave(n // q.shape[2], dim=1)
        scale = (clock[i, last] - initial).exp()
        left = (query * u).sum(-1) * scale
        out = w.new_zeros(len(q), q.shape[1], n, w.shape[-1])
        out[i, last] = left[..., None] * w / math.sqrt(d)
        return out
    t = torch.arange(q.shape[1])[None, :]
    valid = (t >= when[:, None]) & (t <= last[:, None])
    elapsed = (clock - initial[:, None]).clamp_max(0)
    scale = elapsed.exp() * valid[..., None]
    query = unit(q).repeat_interleave(n // q.shape[2], dim=2)
    left = (query * u[:, None]).sum(-1) * scale
    return left[..., None] * w[:, None] / math.sqrt(d)


class Pulse(Compact):
    _control = None
    _on = False
    _diag = None
    final_delta = None
    diagnostic_ns = 0

    def mix(self, x, path, kind):
        if self._control is None or path != self._control[0]:
            return super().mix(x, path, kind)
        self._on = True
        try:
            return super().mix(x, path, kind)
        finally:
            self._on = False

    def _chunked(self, q, k, v, log_g, beta):
        base = super()._chunked(q, k, v, log_g, beta)
        if not self._on:
            return base
        if self._diag is not None:
            raise RuntimeError("Attempted more than one intervention")
        _, layer, arm, when = self._control
        i, last, target, other = core.positions(self._marks)
        value = v[i, target, -1] - v[i, other, -1]
        if arm == 10:
            value = -value
        edit = Edit(layer, when, target, other, value, arm != 5, arm == 7)
        u, w = factors(k, base, edit)
        if arm >= 8:
            change = retain(q, log_g, when, last, u, w, arm == 8)
        else:
            neighbor = None
            if arm == 7:
                neighbor = k[i, other, -1].repeat_interleave(
                    w.size(1) // k.size(3), dim=1
                )
            change = correction(q, k, log_g, beta, when, u, w, neighbor=neighbor)
            valid = torch.arange(q.size(1))[None, :] <= last[:, None]
            change = change * valid[:, :, None, None]
        tick = perf_counter_ns()
        self.final_delta = change[i, last].flatten(1)
        budget = 0.05 * math.sqrt(q.shape[-1]) * base[i, when].norm(dim=-1)
        ratio = (u.norm(dim=-1) * w.norm(dim=-1)) / budget.clamp_min(1e-30)
        if (ratio > 1.00001).any():
            raise ArithmeticError("Write exceeded the per-head cap")
        self._diag = torch.stack(
            [
                ratio.amax(1),
                self.final_delta.norm(dim=1),
                change[i, when].flatten(1).norm(dim=1),
                change.flatten(1).norm(dim=1),
                when.to(q.dtype),
            ],
            dim=1,
        )
        self.diagnostic_ns = perf_counter_ns() - tick
        return base + change

    def _event(self, tokens, marks):
        when = self.prefix.repeat_interleave(2)
        if (
            not torch.equal(marks[::2, 1:], marks[1::2, 1:].flip(1))
            or (marks[:, 1] == marks[:, 2]).any()
            or (marks[::2, 1] >= marks[::2, 2]).any()
            or (when >= marks[:, 0]).any()
            or (when <= marks[:, 1:].amax(1)).any()
        ):
            raise ValueError("Need both report marks before a real source choice")
        i = torch.arange(len(tokens))
        choice = tokens[i, when]
        if (choice[::2] == choice[1::2]).any():
            raise ValueError("No distinguishing token")
        return when

    @torch.no_grad()
    def evaluate(self, tokens, marks, arm, params):
        if type(arm) is not int or arm not in range(len(ARMS)):
            raise ValueError("Unknown path")
        if (arm in (1, 2, 3, 4, 11)) != (params is not None):
            raise ValueError("Wrong path weights")
        if self._control is not None:
            raise RuntimeError("Reentrant correction")
        try:
            self.final_delta = None
            self.diagnostic_ns = 0
            ids = self.prepare(tokens, marks)
            when = self._event(ids, marks)
            if arm < 5:
                score = standard(self, ids, marks, ARMS[arm].split("_")[-1], params)
                return score, score.new_zeros((len(score), 5))
            layers = [
                j
                for j in range(self.start, self.end)
                if self.c["layer_types"][j] == "linear_attention"
            ]
            if not layers:
                raise ValueError("No recurrent GDP layer")
            layer = layers[0]
            self._control = (f"model.layers.{layer}.mixer.", layer, arm, when)
            where = core.positions(marks)
            x = self.encode(ids)
            z = self.finish(x, 1)
            score = core.margin(self, z, where)
            if arm == 11:
                feat = enhance(core.features(x, where))
                score = score + (feat @ params[0]).squeeze(-1)
            if self._diag is None or not torch.isfinite(self._diag).all():
                raise ArithmeticError("Missing or nonfinite intervention")
            return score, self._diag
        finally:
            self._on = False
            self._diag = self._control = None
            self._clear()
