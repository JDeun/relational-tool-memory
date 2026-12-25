"""Conditional layer-25 writes with a narrowed physical read at layer 31."""

from contextlib import contextmanager

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_probe_model import _checked
from rtm_repair_memodaydory_row_model import PackedLast

SITES = (16, 20, 22, 25, 27, 31, 42)

# Suffix._retain rebinds these fields. The original maps and snapshot stay
# intact and must be restored even if a replay raises inside the layer hook.
_MAP = (
    "_recall_trace",
    "_ids",
    "_marks",
    "_snapshot",
    "_shared",
    "gather",
    "expand",
    "_restore",
    "_pad",
    "prefix",
    "n_trimmed",
    "n_valid",
    "n_unique",
)


class Shift(PackedLast):
    """A passive forward with private layer-25 and legacy layer-42 forks."""

    _shift_request = None

    @contextmanager
    def _selected_rows(self, h, selected):
        saved = {key: getattr(self, key) for key in _MAP}
        try:
            # The selector is earlier than the normal layer-42 trace. Retain
            # uses original projection IDs, never pairing unrelated survivors.
            self._recall_trace = (h,)
            yield self._retain(lambda _: selected)
        finally:
            for key, value in saved.items():
                setattr(self, key, value)

    def _replay(self, x, delta, cond, layers):
        """Consume a private state tensor under the currently active row map."""
        pos = core.positions(self._marks)
        h = x[pos[:2]]
        x[pos[:2]] = _checked(torch.where(delta != 0, h + delta, h), h.shape)
        for j in layers:
            x = super().layer(x, j, cond)
        if layers.stop == 32:
            return _checked(x[pos[:2]], h.shape)
        z = self.norm(x) * self.w["model.norm_f.weight"]
        return _checked(core.margin(self, z, pos), (8,))

    def _counterfactuals(self, source, cond, write, result):
        h = result["h25"]
        delta, selected = write(h.clone())
        step = _checked(delta, h.shape).clone()
        if (
            not isinstance(selected, torch.Tensor)
            or selected.device.type != "cpu"
            or selected.layout != torch.strided
            or selected.dtype != torch.bool
            or selected.shape != (8,)
            or step[~selected].any()
        ):
            raise ValueError("Require an eight-row mask and zero shifts outside it")
        result["delta"] = step
        result["selected"] = selected.clone()
        with self._selected_rows(h, result["selected"]) as keep:
            move = step.index_select(0, keep)
            for name, shift in (
                ("positive", move),
                ("reverse", -move),
                ("erase", torch.zeros_like(move)),
                ("reapply", move),
            ):
                endpoint = torch.zeros_like(h)
                if len(keep):
                    x = source.index_select(0, keep)
                    endpoint[keep] = self._replay(x, shift, cond, range(26, 32))
                result[name] = endpoint
        # Both controls recompute from the same untouched selected source.
        result["plain"] = result["erase"].clone()

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._shift_request is None or j not in SITES:
            return out
        write, legacy, result = self._shift_request
        key = f"h{j}"
        if key in result or cond is None or self._recall_request != ("base", None):
            raise RuntimeError("Expected one passive conditioned traversal")
        pos = core.positions(self._marks)
        h = _checked(out[pos[:2]], (8, out.shape[-1]))
        result[key] = h
        if j == 25:
            self._counterfactuals(out, cond, write, result)
        elif j == 42:
            step = _checked(legacy(h.clone()), h.shape).clone()
            result["legacyDelta"] = step
            result["legacyMargin"] = self._replay(
                out.clone(), step, cond, range(43, 52)
            )
            result["zeroMargin"] = self._replay(
                out.clone(), torch.zeros_like(step), cond, range(43, 52)
            )
        return out

    @torch.no_grad()
    def audit(self, ids, loc, write, legacy):
        """Run write(h25) and legacy(h42) on independent endpoint copies.

        Each layer-31 counterfactual is scattered to the original eight rows,
        with zeros in unselected positions. h31 is the full passive read.
        """
        if self._shift_request is not None or self._recall_request is not None:
            raise RuntimeError("Overlapping conditional probes")
        if (
            self.start > 16
            or not 31 < self.end <= 42
            or len(self.c["layer_types"]) != 52
            or self.w["model.embed_tokens.weight"].dtype != torch.float32
            or torch.is_autocast_enabled("cpu")
            or not callable(write)
            or not callable(legacy)
        ):
            raise ValueError("Expected FP32 Dory and two endpoint writers")
        result = {}
        try:
            self._shift_request = write, legacy, result
            result["margin"] = _checked(self.recall(ids, loc, None, "base")[0], (8,))
            if any(f"h{j}" not in result for j in SITES):
                raise RuntimeError("Incomplete traversal")
            return result
        finally:
            self._shift_request = None
