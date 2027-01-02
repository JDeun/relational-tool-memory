"""Retain the report and answer states per row at Dory's input-block exit."""

import torch
from rtm_repair_memodaydory_row_model import PackedLast


class Capsule(PackedLast):
    """One full-width prefill through layer 13, then a full or two-token loop."""

    _capsule_request = None
    _capsule_next = 0

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._capsule_request is None:
            return out
        if j != self._capsule_next:
            raise RuntimeError("Expected one ordered pass over all physical layers")
        self._capsule_next += 1
        writer, _, observe = self._capsule_request
        if observe is None and j != 13:
            return out

        pos = torch.arange(8, device="cpu"), self._marks[:, 0]
        # PackedLast can already have gathered the last token at layer 50.
        h = out.clone() if j == 50 and out.ndim == 2 else out[pos]
        if not torch.isfinite(h).all():
            raise ArithmeticError("Nonfinite endpoint")
        if observe is not None:
            observe(j, h.clone() if j == 13 else h)
        if j != 13 or writer is None:
            return out

        delta = writer(h.clone())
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
            raise ValueError("Expected a finite update matching the eight endpoints")
        if delta.any():
            moved = torch.where(delta != 0, h + delta, h)
            if not torch.isfinite(moved).all():
                raise ArithmeticError("Nonfinite updated endpoint")
            out[pos] = moved
        return out

    def _reduce_input(self):
        if not torch.equal(self._ids, self._snapshot[0]) or not torch.equal(
            self._marks, self._snapshot[1]
        ):
            raise ValueError("Changed prefill tokens or marks")
        rows = torch.arange(8, device="cpu")[:, None]
        pos = self._marks[:, [1, 0]]
        self._encoded = self._encoded[rows, pos]
        if not torch.isfinite(self._encoded).all():
            raise ArithmeticError("Nonfinite retained state")
        # Identical token IDs need not represent identical hidden states.
        # Never share projection ownership across compressed sequences.
        self._ids = self._ids[rows, pos]
        self._marks = torch.zeros_like(self._marks)
        self._marks[:, 0] = 1
        self._snapshot = self._ids.clone(), self._marks.clone()
        self.gather = torch.arange(16, device="cpu")
        self.expand = self.gather.view(8, 2)
        self._restore = self.gather
        self._pad = self.gather[:0]
        self.prefix = torch.zeros_like(self.prefix)
        self._shared = torch.zeros((4, 2), dtype=torch.bool, device="cpu")
        self.n_trimmed = self.n_valid = self.n_unique = 16

    def _one_loop(self, select):
        if self._capsule_request is not None and self._capsule_request[1] == "pair":
            self._reduce_input()
        return super()._one_loop(select)

    @torch.no_grad()
    def capsule(self, ids, loc, writer, mode, observe=None):
        """Return all eight unadjusted final margins in input order.

        observe(j, h) sees an independent copy of each physical endpoint,
        before the optional layer-13 write. writer(h) returns an additive
        endpoint update or None. Both paths use one standard loop and seam.
        """
        if (
            self._capsule_request is not None
            or self._writer_request is not None
            or self._bridge_request is not None
            or self._phase_trace is not None
        ):
            raise RuntimeError("Overlapping capsule reads")
        if (
            self.start != 14
            or not isinstance(mode, str)
            or mode not in ("full", "pair")
            or (writer is not None and not callable(writer))
            or (observe is not None and not callable(observe))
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
                "Expected CPU rows, physical input depth 14 and a capsule mode"
            )
        self._capsule_request = writer, mode, observe
        try:
            keep, margin = self.suffix(
                ids,
                loc,
                None,
                "base",
                lambda h: torch.ones(8, device="cpu", dtype=torch.bool),
            )
            if self._capsule_next != 52 or not torch.equal(
                keep, torch.arange(8, device="cpu")
            ):
                raise RuntimeError("Incomplete capsule pass")
            return margin
        finally:
            self._capsule_request = None
            self._capsule_next = 0
