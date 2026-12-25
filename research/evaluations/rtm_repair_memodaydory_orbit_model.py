"""Isolated final-position layer-17 MLP evaluations from the same layer 16."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_probe_model import Audit, _checked

SITES = (16, 17, 20, 22, 25, 27, 31, 42)
BRANCHES = ("positive", "reverse", "erase", "reapply", "single", "corrected", "linear")


class Orbit(Audit):
    """A passive Dory pass with seven eight-row MLP evaluations and a legacy fork."""

    _orbit_request = None

    def _validate(self, ids, loc):
        if (
            self._orbit_request is not None
            or self._branch_request is not None
            or self._recall_request is not None
            or self._marks is not None
            or self._active
        ):
            raise RuntimeError("Overlapping endpoint probes")
        if (
            len(self.c["layer_types"]) != 52
            or self.start > 16
            or not 17 < self.end <= 42
            or self.c["layer_types"][17] != "mlp"
            or self.w["model.embed_tokens.weight"].dtype != torch.float32
            or torch.is_autocast_enabled("cpu")
            or not isinstance(ids, torch.Tensor)
            or ids.ndim != 2
            or len(ids) != 8
            or not isinstance(loc, torch.Tensor)
            or loc.shape != (8, 3)
            or (loc[:, 1] != loc[:, 2]).any()
        ):
            raise ValueError(
                "Require eight isolated FP32 Dory rows and a conditioned layer-17 MLP"
            )

    @torch.no_grad()
    def prior16(self, ids, loc):
        """Compute only layers zero through sixteen of the previous input."""
        self._validate(ids, loc)
        try:
            self._recall_request = ("base", None)
            x = self.encode(self.prepare(ids, loc))
            self._active = True
            x = x + x
            self._encoded = None
            cond = self.conditions(1)[0]
            for j in range(self.start, 17):
                x = self.layer(x, j, cond)
            return _checked(x[core.positions(self._marks)[:2]], (8, x.shape[-1]))
        finally:
            self._recall_request = self._recall_trace = None
            self._clear()

    def _endpoint17(self, h, delta, cond):
        delta = _checked(delta, h.shape)
        x = _checked(torch.where(delta != 0, h + delta, h), h.shape)
        u, scale, path = self._inputs_at(17, x, cond)
        up = self.linear(path + "up_proj", u)
        out = x + scale * self.linear(path + "down_proj", up.relu_().square_())
        return _checked(out, h.shape)

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._orbit_request is None or j not in SITES:
            return out
        write, legacy, result = self._orbit_request
        key = f"h{j}"
        if key in result or cond is None or self._recall_request != ("base", None):
            raise RuntimeError("Expected one passive traversal")
        pos = core.positions(self._marks)
        h = _checked(out[pos[:2]], (8, out.shape[-1]))
        result[key] = h
        if j == 16:
            shifts = write(h.clone())
            if not isinstance(shifts, dict) or set(shifts) != set(BRANCHES):
                raise ValueError("Expected seven endpoint shifts")
            for name in BRANCHES:
                result[name] = self._endpoint17(h, shifts[name], cond)
            result["delta"] = shifts["positive"].clone()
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
        """Call write(h16) and legacy(h42) once with private FP32 copies."""
        self._validate(ids, loc)
        if not callable(write) or not callable(legacy):
            raise TypeError("Expected two endpoint writers")
        result = {}
        try:
            self._orbit_request = write, legacy, result
            result["margin"] = _checked(self.recall(ids, loc, None, "base")[0], (8,))
            if any(f"h{j}" not in result for j in SITES):
                raise RuntimeError("Incomplete traversal")
            return result
        finally:
            self._orbit_request = None
