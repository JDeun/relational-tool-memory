"""Unconditioned Dory prefix capture and independent layer-6/13 MLP reads."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_grid_model import Grid
from rtm_repair_memodaydory_probe_model import _checked

SITES = (5, 6, 11, 12, 13)


class Ladder(Grid):
    def _prefix_sites(self, ids, loc, sites):
        self._validate(ids, loc)
        kinds = self.c["layer_types"]
        if tuple(kinds[5:7]) != ("full_attention", "mlp") or tuple(kinds[11:14]) != (
            "linear_attention",
            "full_attention",
            "mlp",
        ):
            raise ValueError("Unexpected Dory prefix architecture")
        try:
            tokens = self.prepare(ids, loc)
            self._active = True
            weight = self.w["model.embed_tokens.weight"]
            if (tokens < 0).any() or (tokens >= len(weight)).any():
                raise ValueError("Invalid token ID")
            x = F.embedding(tokens, weight)
            result = {}
            for j in range(sites[-1] + 1):
                x = self.layer(x, j)
                if j in sites:
                    result[f"h{j}"] = self._last(x)
            return result
        finally:
            self._clear()

    @torch.no_grad()
    def capture(self, ids, loc):
        """Read passive endpoints before entering the recurrent tower."""
        return self._prefix_sites(ids, loc, SITES)

    @torch.no_grad()
    def early(self, ids, loc):
        """Physically stop immediately after the first full attention layer."""
        return self._prefix_sites(ids, loc, (5,))["h5"]

    @torch.no_grad()
    def endpoint(self, x, j):
        """Apply only the unconditioned native MLP to independent 2-D states."""
        if (
            type(j) is not int
            or j not in (6, 13)
            or j >= self.start
            or self.c["layer_types"][j] != "mlp"
            or self.w["model.embed_tokens.weight"].dtype != torch.float32
            or torch.is_autocast_enabled("cpu")
            or not isinstance(x, torch.Tensor)
            or x.ndim != 2
        ):
            raise ValueError("Expected layer 6 or 13 and FP32 endpoint rows")
        _checked(x, (len(x), self.c["hidden_size"]))
        path = f"model.layers.{j}."
        u = self.norm(x) * self.w[path + "norm.weight"]
        up = self.linear(path + "mixer.up_proj", u)
        update = self.linear(path + "mixer.down_proj", up.relu_().square_())
        return _checked(x + update, x.shape)
