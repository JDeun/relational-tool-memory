"""Replay only the edited endpoints following a single pass at layer 42.

A context denotes exactly one ordered input batch. It accepts new gates, never
new input tokens or positions. The prefix remains independent of those gates
because none of the suffix mixers can see a later position.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType

import rtm_repair_memodaydory_last_gdp as gdp
import rtm_repair_memodaydory_last_kv as kv
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_recall_model import _write

_MIX = {"linear_attention": gdp, "full_attention": kv}


def _stamp(weights):
    return tuple((k, id(v), v._version) for k, v in weights.items())


def _gate(g, batch, dtype):
    if (
        not isinstance(g, torch.Tensor)
        or g.device.type != "cpu"
        or g.dtype != dtype
        or g.layout != torch.strided
        or g.shape != (batch // 2,)
        or not torch.isfinite(g).all()
        or (g.abs() > 1).any()
    ):
        raise ValueError("Expected one finite signed gate in [-1,1] per pair")


@dataclass(frozen=True, eq=False)
class Context:
    source: object
    signature: tuple
    h42: torch.Tensor
    encoded: torch.Tensor | None
    prefix: MappingProxyType
    versions: tuple

    def tensors(self):
        yield self.h42
        if self.encoded is not None:
            yield self.encoded
        for group in self.prefix.values():
            yield from group

    def retained(self):
        stores = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in self.tensors()
        }
        return sum(stores.values())


@dataclass
class _Pass:
    last: torch.Tensor | None = None
    gate: torch.Tensor | None = None
    collect: dict | None = None
    saved: Context | None = None
    trace: tuple | None = None


class Last(Dory):
    """CPU toy, one loop, final-position margin for vocabulary rows 1 and 2."""

    _job = None

    def __init__(self, cfg, weights):
        super().__init__(cfg, weights)
        if (
            len(cfg["layer_types"]) != 52
            or not 0 <= self.start <= 42
            or not self.start < self.end <= 52
            or any(
                t.device.type != "cpu" or t.dtype not in (torch.float32, torch.float64)
                for t in weights.values()
            )
        ):
            raise ValueError("Expected a 52-layer CPU fixture with one layer-42 read")
        self._owner = object()

    def _signature(self):
        return repr(self.c), self.start, self.end, self.gdp, _stamp(self.w)

    @contextmanager
    def _using(self, job):
        if self._job is not None:
            raise RuntimeError("Overlapping replay requests")
        self._job = job
        try:
            yield job
        finally:
            self._job = None

    def layer(self, x, j, cond=None):
        y = super().layer(x, j, cond)
        job = self._job
        if j == 42 and job is not None and job.gate is not None:
            rows = torch.arange(len(y))
            h = y[rows, job.last]
            delta = _write(h, job.gate)
            job.trace = h, delta
            active = job.gate.repeat_interleave(2) != 0
            y[rows[active], job.last[active]] += delta[active]
        return y

    def mix(self, x, path, kind):
        job = self._job
        if job is not None and kind != "mlp" and int(path.split(".")[2]) > 42:
            if job.saved is not None:
                return _MIX[kind].replay(self, x, path, job.saved.prefix[path])
            if job.collect is not None:
                job.collect[path] = _MIX[kind].cache(self, x, path, job.last)
        return super().mix(x, path, kind)

    def _validate(self, ids, last):
        vocab = self.w["model.embed_tokens.weight"]
        if (
            not all(
                isinstance(t, torch.Tensor)
                and t.device.type == "cpu"
                and t.layout == torch.strided
                and t.dtype == torch.long
                for t in (ids, last)
            )
            or ids.ndim != 2
            or not ids.numel()
            or len(ids) % 2
            or last.shape != (len(ids),)
            or (last < 0).any()
            or (last >= ids.shape[1]).any()
            or (ids < 0).any()
            or (ids >= len(vocab)).any()
        ):
            raise ValueError(
                "Expected paired CPU token rows and one valid endpoint per row"
            )
        return vocab.dtype

    def _margin(self, final):
        head = self.w["lm_head.weight"]
        scores = final @ (head[1] - head[2])
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Invalid endpoint margins")
        return scores

    @torch.no_grad()
    def base(self, ids, last):
        self._validate(ids, last)
        final = self.finish(self.encode(ids), 1)[torch.arange(len(ids)), last]
        return self._margin(final)

    @torch.no_grad()
    def _forward(self, ids, last, gate, keep):
        dtype = self._validate(ids, last)
        _gate(gate, len(ids), dtype)
        with self._using(_Pass(last, gate, {} if keep else None)) as job:
            rows = torch.arange(len(ids))
            encoded = self.encode(ids)
            final = self.finish(encoded, 1)[rows, last]
            h, delta = job.trace
            result = (h, delta, final, self._margin(final))
            if not keep:
                return result
            # Never keep a view into an entire sequence. No state from the old
            # endpoint edit or a padded position can enter the next update.
            start = encoded[rows, last] if self.end > 42 else None
            prefix = MappingProxyType(job.collect)
            hidden = h.clone()
            tensors = (
                [hidden]
                + ([] if start is None else [start])
                + [v for state in prefix.values() for v in state]
            )
            ctx = Context(
                self._owner,
                self._signature(),
                hidden,
                start,
                prefix,
                tuple(t._version for t in tensors),
            )
            return ctx, result

    def full(self, ids, last, gate):
        return self._forward(ids, last, gate, False)

    def capture(self, ids, last, gate):
        return self._forward(ids, last, gate, True)

    @torch.no_grad()
    def replay(self, ctx, gate):
        if (
            not isinstance(ctx, Context)
            or ctx.source is not self._owner
            or self._signature() != ctx.signature
            or tuple(t._version for t in ctx.tensors()) != ctx.versions
        ):
            raise ValueError("Stale, mutated or foreign endpoint context")
        h = ctx.h42
        _gate(gate, len(h), h.dtype)
        delta = _write(h, gate)
        x = torch.where((gate.repeat_interleave(2) != 0)[:, None], h + delta, h)[
            :, None
        ]
        with self._using(_Pass(saved=ctx)):
            cond = self.conditions(1)[0]
            if self.end > 42:
                for j in range(43, self.end):
                    x = self.layer(x, j, cond)
                # At the first loop exit, state and original coincide.
                s = ctx.encoded[:, None]
                step = torch.sigmoid(
                    self.linear("model.state_update.proj", s + s)
                ) * F.softplus(self.w["model.state_update.base_alpha_raw"])
                proposal = s + step * (x - s)
                x = s + (self.linear("model.loop_seam.exit_gate", cond) + 1) * (
                    proposal - s
                )
            for j in range(max(self.end, 43), 52):
                x = self.layer(x, j, cond)
            final = (self.norm(x) * self.w["model.norm_f.weight"])[:, 0]
            return h.clone(), delta, final, self._margin(final)
