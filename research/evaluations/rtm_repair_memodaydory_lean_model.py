"""CPU inference scratch-space reductions shared by every paired read mode."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_compact import Compact
from rtm_repair_memodaydory_model import Dory


class LeanMixin:
    """Place before Recall or Compact. All scratch storage is local to a mixer.

    The single-pass study keeps the original layer hooks, GDP batch size,
    intervention, state validation, and final readout for every treatment.
    """

    def _lean_dense(self, rows):
        # Same row map and padding as Compact.linear, after the last rowwise op.
        dense = rows.index_select(0, self._restore)
        if self._pad.numel():
            dense.index_fill_(0, self._pad, 0)
        return dense.view(*self._ids.shape, -1)

    def _lean_mlp(self, x, path):
        # restore[gather] is unnecessary between two rowwise projections.
        # Only the private up-projection output is modified in place.
        selected = x.flatten(0, 1).index_select(0, self.gather)
        up = self.linear(path + "up_proj", selected)
        del selected
        down = self.linear(path + "down_proj", up.relu_().square_())
        del up
        return self._lean_dense(down)

    def _lean_convolution(self, x, path, sizes):
        # Build the left-padded V/K/Q buffer directly, one projection at a
        # time. Keep sequence positions separate for the causal convolution.
        kernel = self.w[path + "conv1d.weight"][:, 0]
        width = kernel.shape[1]
        b, t, _ = x.shape
        padded = x.new_empty((b, t + width - 1, sum(sizes)))
        padded[:, : width - 1].zero_()
        selected = x.flatten(0, 1).index_select(0, self.gather)
        start = 0
        for tag, size in zip("vkq", sizes, strict=True):
            rows = self.linear(path + tag + "_proj", selected)
            padded[:, width - 1 :, start : start + size].copy_(self._lean_dense(rows))
            start += size
            del rows
        del selected
        convolved = (padded.unfold(1, width, 1) * kernel).sum(-1)
        del padded
        return F.silu(convolved, inplace=True).split(sizes, dim=-1)

    def _lean_attention(self, x, path):
        c = self.c
        b, t, _ = x.shape
        m = c["linear_num_householder"]
        n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
        h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
        v, k, q = self._lean_convolution(x, path, (m * n * f, m * h * d, h * d))
        rate = self.w[path + "A_log"].exp()
        decay = -rate * F.softplus(
            self.linear(path + "a_proj", x) + self.w[path + "dt_bias"]
        )
        beta = torch.sigmoid(self.linear(path + "b_proj", x)).reshape(b, t, m, n)
        out = self.gdp(
            q.reshape(b, t, h, d),
            k.reshape(b, t, m, h, d),
            v.reshape(b, t, m, n, f),
            decay,
            beta,
        )
        del q, k, v, decay, beta
        gated = out.reshape(b, t, n * f) * F.silu(self.linear(path + "z_proj", x))
        del out
        grouped = self.norm(gated.reshape(b, t, h, -1)).reshape(b, t, n * f)
        del gated
        return self.linear(path + "out_proj", grouped * self.w[path + "norm.weight"])

    def mix(self, x, path, kind):
        original = super().mix
        if (
            kind not in ("mlp", "linear_attention")
            or not isinstance(self, Compact)
            or not self._active
            or getattr(original, "__func__", None) is not Dory.mix
            or getattr(self, "_bank", None) is not None
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cpu")
            or x.device.type != "cpu"
            or x.dtype not in (torch.float32, torch.float64)
            or x.ndim != 3
            or x.shape[:2] != self._ids.shape
        ):
            return original(x, path, kind)
        if kind == "mlp":
            return self._lean_mlp(x, path)
        return self._lean_attention(x, path)
