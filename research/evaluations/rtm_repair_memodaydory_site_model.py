"""Read or write isolated last-token states at physical Dory layers."""

import torch
from rtm_repair_memodaydory_row_model import PackedLast


class Sites(PackedLast):
    """One complete pass, with no answer transfer, row removal or early exits."""

    _site_request = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._site_request is None:
            return out
        layers, write, trace = self._site_request
        if j not in layers:
            return out
        if len(trace) >= len(layers) or j != layers[len(trace)]:
            raise RuntimeError("Unexpected intervention order")

        # PackedLast may represent the whole layer-50 result by its endpoints.
        # Advanced indexing at other layers already makes an independent copy.
        pos = torch.arange(8, device="cpu"), self._marks[:, 0]
        if out.ndim == 2 and j == 50:
            h = out.clone()
        elif out.ndim == 3:
            h = out[pos]
        else:
            raise RuntimeError("Unexpected layer output layout")
        if not torch.isfinite(h).all():
            raise ArithmeticError("Nonfinite endpoint")
        trace[j] = h
        delta = None if write is None else write(j, h.clone())
        if delta is None:
            return out
        if (
            not isinstance(delta, torch.Tensor)
            or delta.layout != torch.strided
            or delta.device != h.device
            or delta.dtype != h.dtype
            or delta.shape != h.shape
            or not torch.isfinite(delta).all()
        ):
            raise ValueError("Expected a finite additive update matching the endpoints")
        if not delta.any():
            return out
        new = torch.where(delta != 0, h + delta, h)
        if not torch.isfinite(new).all():
            raise ArithmeticError("Nonfinite updated endpoint")
        if out.ndim == 2:
            return new
        result = out.clone()
        result[pos] = new
        return result

    @torch.no_grad()
    def sites(self, ids, loc, layers, write=None):
        """Return final margins and an ordered {layer: pre-write endpoint} map.

        Use ascending, zero-based layer numbers. Each selected output is read
        once, before the recurrent exit gate if it ends the recurrent block.
        A writer sees only (layer, private endpoint copy) and returns either
        a displacement or None. Earlier writes can influence subsequent reads.
        The inherited base recall at layer 42 stays passive in every arm.
        """
        if (
            self._site_request is not None
            or self._writer_request is not None
            or self._bridge_request is not None
        ):
            raise RuntimeError("Overlapping site reads")
        if (
            not isinstance(layers, (tuple, list))
            or any(type(j) is not int or not 0 <= j < 52 for j in layers)
            or list(layers) != sorted(set(layers))
            or (write is not None and not callable(write))
            or torch.is_autocast_enabled("cpu")
            or any(
                not isinstance(t, torch.Tensor)
                or t.layout != torch.strided
                or t.device.type != "cpu"
                or t.dtype != torch.long
                for t in (ids, loc)
            )
        ):
            raise ValueError(
                "Expected CPU token rows, ascending sites and an optional writer"
            )
        trace = {}
        layers = tuple(layers)
        self._site_request = layers, write, trace
        try:
            margin = self.recall(ids.clone(), loc.clone(), None, "base")[0]
            if tuple(trace) != layers:
                raise RuntimeError("Missing intervention")
            return margin, trace
        finally:
            self._site_request = None
