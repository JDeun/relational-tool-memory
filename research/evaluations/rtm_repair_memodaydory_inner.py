"""Apply a disposable edit to a single recurrent GDP layer during paired prefill."""

from dataclasses import dataclass
from math import sqrt

import torch
from rtm_repair_memodaydory_compact import Compact
from rtm_repair_memodaydory_delta import address, correction


@dataclass(frozen=True)
class Edit:
    layer: int
    when: torch.Tensor
    target: torch.Tensor
    neighbor: torch.Tensor
    value: torch.Tensor
    protect: bool = True
    reproject: bool = False


def factors(keys, read, edit):
    """Cap each rank-one increment using a lower bound on the state norm."""
    b, _t, _, h, d = keys.shape
    n = read.size(2)
    row = torch.arange(b, device=keys.device)
    left = address(
        keys[row, edit.target, -1], keys[row, edit.neighbor, -1], edit.protect
    )
    left = left.repeat_interleave(n // h, dim=1)
    max_len = 0.05 * sqrt(d) * read[row, edit.when].norm(dim=-1, keepdim=True)
    right = edit.value
    size = right.norm(dim=-1, keepdim=True)
    rate = (max_len / size.clamp_min(1e-30)).clamp(max=1)
    return left, right * rate


class Edited(Compact):
    """Use the same linear projections, recurrence, chunk size and loop budget."""

    _edit = None
    _inject = False
    _done = False

    def _check(self, edit):
        n = len(self._ids)
        if (
            type(edit.layer) is not int
            or not self.start <= edit.layer < self.end
            or self.c["layer_types"][edit.layer] != "linear_attention"
            or type(edit.protect) is not bool
            or type(edit.reproject) is not bool
            or (edit.reproject and not edit.protect)
        ):
            raise ValueError("Select one recurrent GDP layer")
        for x in (edit.when, edit.target, edit.neighbor):
            if (
                x.shape != (n,)
                or x.device.type != "cpu"
                or x.dtype != torch.long
                or (x < 0).any()
            ):
                raise ValueError("Invalid event indices")
        if (
            (edit.when > self._marks[:, 0]).any()
            or (edit.target > edit.when).any()
            or (edit.neighbor > edit.when).any()
        ):
            raise ValueError("Cannot address a future or padded position")
        if (
            edit.value.shape
            != (n, self.c["linear_num_value_heads"], self.c["linear_value_head_dim"])
            or edit.value.device.type != "cpu"
            or edit.value.dtype != self.w["model.embed_tokens.weight"].dtype
            or not torch.isfinite(edit.value).all()
        ):
            raise ValueError("Invalid edit values")
        shared = (edit.when.reshape(-1, 2) < self.prefix[:, None]).any(1)
        for x in (edit.when, edit.target, edit.neighbor, edit.value):
            if not torch.equal(x[::2][shared], x[1::2][shared]):
                raise ValueError("A shared prefix needs the same edit on both rows")

    def mix(self, x, path, kind):
        if (
            self._edit is None
            or self._done
            or path != f"model.layers.{self._edit.layer}.mixer."
        ):
            return super().mix(x, path, kind)
        self._inject = True
        try:
            return super().mix(x, path, kind)
        finally:
            self._inject = False

    def _add(self, q, k, v, log_g, beta, base, u, w):
        neighbor = None
        if self._edit.reproject:
            key = k[torch.arange(len(q)), self._edit.neighbor, -1]
            neighbor = key.repeat_interleave(u.size(1) // key.size(1), dim=1)
        return base + correction(
            q, k, log_g, beta, self._edit.when, u, w, neighbor=neighbor
        )

    def _chunked(self, q, k, v, log_g, beta):
        base = super()._chunked(q, k, v, log_g, beta)
        if not self._inject:
            return base
        if self._done:
            raise RuntimeError("Attempted multiple edits")
        self._done = True
        u, w = factors(k, base, self._edit)
        return self._add(q, k, v, log_g, beta, base, u, w)

    @torch.no_grad()
    def read(self, tokens, marks, loops, edit=None):
        if self._edit is not None:
            raise RuntimeError("Reentrant call")
        try:
            ids = self.prepare(tokens, marks)
            if edit is not None:
                self._check(edit)
                self._edit = edit
            result = self.finish(self.encode(ids), loops)
            if edit is not None and not self._done:
                raise RuntimeError("Edit never reached the selected layer")
            return result
        finally:
            self._done = self._inject = False
            self._edit = None
            self._clear()
