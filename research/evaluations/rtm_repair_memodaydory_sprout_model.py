"""Pairwise CPU readout before and after Dory's first GDP and MLP."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_row_model import PackedLast


def _check(weight, ids, loc):
    if (
        torch.is_autocast_enabled("cpu")
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            for t in (weight, ids, loc)
        )
        or weight.ndim != 2
        or not weight.numel()
        or weight.dtype not in (torch.float32, torch.float64)
        or ids.dtype != torch.long
        or ids.ndim != 2
        or len(ids) not in (2, 8)
        or loc.dtype != torch.long
        or loc.shape != (len(ids), 3)
        or (loc[:, 1] != loc[:, 2]).any()
        or (loc[:, 1] < 0).any()
        or (loc[:, 1] >= loc[:, 0]).any()
        or (loc[:, 0] >= ids.shape[1]).any()
        or (ids < 0).any()
        or (ids >= len(weight)).any()
    ):
        raise ValueError(
            "Expected two or eight isolated rows and a CPU embedding table"
        )


@torch.no_grad()
def pool(weight, ids, loc):
    """Return FP64 weighted means for report and question, including endpoints."""
    _check(weight, ids, loc)
    if ids[torch.arange(ids.size(1), device="cpu") > loc[:, :1]].any():
        raise ValueError("Expected zero right padding")

    def mean(tokens):
        # Only this span is materialized. index_select gives private storage
        # even when the original table already uses FP64.
        n = len(tokens)
        values = weight.index_select(0, tokens).double()
        order = torch.arange(1, n + 1, dtype=torch.float64, device="cpu")
        return values.mul_(order[:, None]).sum(dim=0) / (n * (n + 1) // 2)

    record = torch.empty((len(ids), weight.shape[1]), device="cpu", dtype=torch.float64)
    question = torch.empty_like(record)
    for i, (end, boundary, _) in enumerate(loc.tolist()):
        record[i] = mean(ids[i, : boundary + 1])
        question[i] = mean(ids[i, boundary + 1 : end + 1])
    if not torch.isfinite(record).all() or not torch.isfinite(question).all():
        raise ArithmeticError("Nonfinite pooled span")
    return record, question


class Sprout(PackedLast):
    """Run exactly layers 0 and 1 after a private endpoint embedding update."""

    @torch.no_grad()
    def front(self, ids, loc, delta=None):
        """Return native precision endpoints before the write and after 0 and 1."""
        if self._active or self._marks is not None or self._recall_request is not None:
            raise RuntimeError("Overlapping prefill request")
        weight = self.w["model.embed_tokens.weight"]
        _check(weight, ids, loc)
        if self.start < 2 or tuple(self.c["layer_types"][:2]) != (
            "linear_attention",
            "mlp",
        ):
            raise ValueError("Expected an unconditioned GDP and MLP")
        if delta is not None and (
            not isinstance(delta, torch.Tensor)
            or delta.device.type != "cpu"
            or delta.layout != torch.strided
            or delta.dtype != weight.dtype
            or delta.shape != (len(ids), weight.shape[1])
            or not torch.isfinite(delta).all()
        ):
            raise ValueError("Expected a finite displacement matching the endpoints")

        try:
            tokens = self.prepare(ids, loc)
            self._active = True
            x = F.embedding(tokens, weight)
            pos = torch.arange(len(ids), device="cpu"), self._marks[:, 0]
            # Advanced indexing returns independent endpoint copies. Compact
            # never shares these final positions, even for identical inputs.
            pre = x[pos]
            if not torch.isfinite(pre).all():
                raise ArithmeticError("Nonfinite original endpoint")
            if delta is not None:
                moved = torch.where(delta != 0, pre + delta, pre)
                if not torch.isfinite(moved).all():
                    raise ArithmeticError("Nonfinite displaced endpoint")
                x[pos] = moved
                del moved
            x = self.layer(x, 0)
            h0 = x[pos]
            x = self.layer(x, 1)
            h1 = x[pos]
            if not torch.isfinite(h0).all() or not torch.isfinite(h1).all():
                raise ArithmeticError("Nonfinite first-block endpoint")
            return pre, h0, h1
        finally:
            self._clear()
