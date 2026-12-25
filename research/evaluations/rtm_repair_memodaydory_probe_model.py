"""Shared-prefix counterfactuals for the 27-to-31 and 42-to-output probes.

Each branch starts with a private copy of all token states. Its replay is
evidence about predictions, not an independent latency or peak measurement.
"""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_row_model import PackedLast


def _checked(value, shape):
    if (
        not isinstance(value, torch.Tensor)
        or value.device.type != "cpu"
        or value.layout != torch.strided
        or value.dtype != torch.float32
        or value.shape != shape
        or not torch.isfinite(value).all()
    ):
        raise ValueError("Expected a finite FP32 CPU tensor of the requested shape")
    return value


class Audit(PackedLast):
    """Preserve a passive recall while replaying isolated suffixes at two sites."""

    _branch_request = None

    def _replay(self, source, pos, delta, cond, layers):
        x = source.clone()
        h = x[pos[:2]]
        x[pos[:2]] = _checked(torch.where(delta != 0, h + delta, h), h.shape)
        # Neither range crosses the recurrent exit. Reuse its original condition,
        # token grouping and passive recall flags, bypassing only our own hook.
        for j in layers:
            x = super().layer(x, j, cond)
        if layers.stop == 32:
            return _checked(x[pos[:2]], h.shape)
        z = self.norm(x) * self.w["model.norm_f.weight"]
        return _checked(core.margin(self, z, pos), (8,))

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._branch_request is None or j not in (25, 27, 31, 42):
            return out
        write, legacy, result = self._branch_request
        key = f"h{j}"
        if key in result or cond is None or self._recall_request != ("base", None):
            raise RuntimeError("Expected one passive conditioned traversal")
        pos = core.positions(self._marks)
        # Advanced indexing copies each endpoint independently of the live state.
        h = _checked(out[pos[:2]], (8, out.shape[-1]))
        result[key] = h
        if j == 27:
            step = _checked(write(result["h25"].clone(), h.clone()), h.shape).clone()
            result["delta"] = step
            for name, shift in (
                ("positive", step),
                ("reverse", -step),
                ("erase", torch.zeros_like(step)),
                ("reapply", step),
            ):
                result[name] = self._replay(out, pos, shift, cond, range(28, 32))
        elif j == 42:
            step = _checked(legacy(h.clone()), h.shape).clone()
            result["legacyDelta"] = step
            result["legacyMargin"] = self._replay(out, pos, step, cond, range(43, 52))
            result["zeroMargin"] = self._replay(
                out, pos, torch.zeros_like(step), cond, range(43, 52)
            )
        return out

    @torch.no_grad()
    def audit(self, ids, loc, write, legacy):
        """Pass private endpoint copies to write(h25, h27) and legacy(h42) once."""
        if self._branch_request is not None or self._recall_request is not None:
            raise RuntimeError("Overlapping counterfactual reads")
        if (
            self.start > 25
            or not 31 < self.end <= 42
            or len(self.c["layer_types"]) != 52
            or self.w["model.embed_tokens.weight"].dtype != torch.float32
            or torch.is_autocast_enabled("cpu")
            or not callable(write)
            or not callable(legacy)
        ):
            raise ValueError("Expected FP32 Dory with two valid endpoint writers")
        result = {}
        try:
            self._branch_request = write, legacy, result
            margin = self.recall(ids, loc, None, "base")[0]
            if len(result) != 12:
                raise RuntimeError("Incomplete branch traversal")
            result["margin"] = _checked(margin, (8,))
            return result
        finally:
            self._branch_request = None
