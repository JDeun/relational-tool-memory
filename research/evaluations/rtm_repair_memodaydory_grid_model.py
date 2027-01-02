"""Read layer 11 before recurrence and evaluate routed layer-19 endpoints at MLP 20."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_probe_model import Audit, _checked

SITES = (11, 16, 19, 20, 22, 25, 27, 31, 42)
BRANCHES = (
    "positive",
    "reverse",
    "erase",
    "reapply",
    "single",
    "corrected",
    "plus",
    "minus",
)


class Grid(Audit):
    """A passive audit, truncated training forward and physically shortened deployment."""

    _grid_request = None

    def _validate(self, ids, loc):
        if (
            self._grid_request is not None
            or self._branch_request is not None
            or self._recall_request is not None
            or self._active
            or self._marks is not None
        ):
            raise RuntimeError("Overlapping grid probes")
        if (
            (self.start, self.end, len(self.c["layer_types"])) != (14, 38, 52)
            or self.c["layer_types"][20] != "mlp"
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
                "Expected eight isolated FP32 Dory rows with a layer-20 MLP"
            )

    def _prefix11(self, ids, loc):
        tokens = self.prepare(ids, loc)
        self._active = True
        x = F.embedding(tokens, self.w["model.embed_tokens.weight"])
        for j in range(12):
            x = self.layer(x, j)
        return x

    def _last(self, x):
        return _checked(x[core.positions(self._marks)[:2]], (8, x.shape[-1]))

    @torch.no_grad()
    def training(self, ids, loc):
        """Return passive h11, h19 and h20, with no route or later execution."""
        self._validate(ids, loc)
        try:
            x = self._prefix11(ids, loc)
            h11 = self._last(x)
            for j in range(12, self.start):
                x = self.layer(x, j)
            cond = self.conditions(1)[0]
            x = x + x
            for j in range(self.start, 20):
                x = self.layer(x, j, cond)
            h19 = self._last(x)
            return h11, h19, self._last(self.layer(x, 20, cond))
        finally:
            self._clear()

    def _endpoint20(self, h, cond):
        """The input is an absolute state, never a displacement."""
        x = _checked(h, (8, self.w["model.embed_tokens.weight"].shape[1]))
        u, scale, path = self._inputs_at(20, x, cond)
        up = self.linear(path + "up_proj", u)
        return _checked(
            x + scale * self.linear(path + "down_proj", up.relu_().square_()), x.shape
        )

    @torch.no_grad()
    def deploy(self, ids, loc, route):
        """Run only layers 0–11, the selected predictor and the endpoint MLP."""
        self._validate(ids, loc)
        try:
            h11 = self._last(self._prefix11(ids, loc))
            prediction = route(h11)
            return self._endpoint20(prediction, self.conditions(1)[0])
        finally:
            self._clear()

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._grid_request is None or j not in SITES:
            return out
        route, legacy, result = self._grid_request
        key = f"h{j}"
        if (
            key in result
            or (cond is None) != (j == 11)
            or self._recall_request != ("base", None)
        ):
            raise RuntimeError("Expected one passive traversal")
        h = self._last(out)
        result[key] = h
        if j == 11:
            predictions = route(h.clone())
            if not isinstance(predictions, dict) or set(predictions) != set(BRANCHES):
                raise ValueError("Expected eight layer-19 predictions")
            # The input tower has no condition. Reconstruct the one-loop
            # condition explicitly, before the passive traversal reaches 14.
            condition = self.conditions(1)[0]
            for name in BRANCHES:
                result[name] = self._endpoint20(predictions[name], condition)
        elif j == 42:
            pos = core.positions(self._marks)
            step = _checked(legacy(h.clone()), h.shape).clone()
            result["legacyDelta"] = step
            result["legacyMargin"] = self._replay(out, pos, step, cond, range(43, 52))
            result["zeroMargin"] = self._replay(
                out, pos, torch.zeros_like(step), cond, range(43, 52)
            )
        return out

    @torch.no_grad()
    def audit(self, ids, loc, route, legacy):
        """Call route(h11) before any later reads and legacy(h42) once."""
        self._validate(ids, loc)
        if not callable(route) or not callable(legacy):
            raise TypeError("Expected route and legacy callbacks")
        result = {}
        try:
            self._grid_request = route, legacy, result
            result["margin"] = _checked(self.recall(ids, loc, None, "base")[0], (8,))
            if any(f"h{j}" not in result for j in SITES):
                raise RuntimeError("Incomplete grid audit")
            return result
        finally:
            self._grid_request = None
