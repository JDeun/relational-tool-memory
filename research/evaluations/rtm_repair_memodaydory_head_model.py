"""Shared grouped Dory CPU prefill with optional endpoints-only last two layers."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_head_conv import TapMixin
from rtm_repair_memodaydory_head_gdp import grouped
from rtm_repair_memodaydory_model import parallel
from rtm_repair_memodaydory_slope_write import Writer


class Shared(TapMixin, Writer):
    """Eligible for all report treatments, including base and direct controls."""

    def _groups(self, q, k, v, decay, beta, last=None):
        outputs = []
        for i in range(0, len(q), self.chunk):
            part = slice(i, i + self.chunk)
            outputs.append(
                grouped(
                    q[part],
                    k[part],
                    v[part],
                    decay[part],
                    beta[part],
                    block=2,
                    last=None if last is None else last[part],
                )
            )
        return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]

    def _chunked(self, q, k, v, log_g, beta):
        if self.backend is not parallel:
            return super()._chunked(q, k, v, log_g, beta)
        return self._groups(q, k, v, log_g, beta)


class Endpoint(Shared):
    """Discard states after their final causal use only inside a margin read.

    An ordinary prepare/encode/finish still yields all the positions. During
    recall or a retained suffix, layer 50 instead emits [B,D]. Layer 51
    consumes this private representation then scatters only the requested
    positions for the usual final norm and margin. No later token mixers exist.
    """

    def _inputs_at(self, j, x, cond):
        path = f"model.layers.{j}."
        transform = path + "loop_conditioning."
        u = self.norm(x) * self.w[path + "norm.weight"]
        u = (1 + self.linear(transform + "gamma_head", cond)) * u + self.linear(
            transform + "beta_head", cond
        )
        bottleneck = self.linear(transform + "down_proj", u) * self.linear(
            transform + "adapter_gate", cond
        )
        u = u + self.linear(transform + "up_proj", bottleneck)
        return u, 1 + self.linear(transform + "gate_head", cond), path + "mixer."

    def _read_last(self, x, cond):
        c = self.c
        b, t, _ = x.shape
        rows = torch.arange(b, device=x.device)
        last = self._marks[:, 0]
        u, scale, path = self._inputs_at(50, x, cond)
        m = c["linear_num_householder"]
        h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
        n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
        v, k, q = self._lean_convolution(u, path, (m * n * f, m * h * d, h * d))
        rate = self.w[path + "A_log"].exp()
        decay = -rate * F.softplus(
            self.linear(path + "a_proj", u) + self.w[path + "dt_bias"]
        )
        beta = torch.sigmoid(self.linear(path + "b_proj", u)).reshape(b, t, m, n)
        y = self._groups(
            q.reshape(b, t, h, d),
            k.reshape(b, t, m, h, d),
            v.reshape(b, t, m, n, f),
            decay,
            beta,
            last,
        )
        del v, k, q, decay, beta
        gated = y.reshape(b, n * f) * F.silu(
            self.linear(path + "z_proj", u[rows, last])
        )
        normalized = self.norm(gated.reshape(b, h, -1)).reshape(b, n * f)
        update = self.linear(
            path + "out_proj", normalized * self.w[path + "norm.weight"]
        )
        return x[rows, last] + scale * update

    def _terminal_mlp(self, x, cond):
        u, scale, path = self._inputs_at(51, x, cond)
        up = self.linear(path + "up_proj", u)
        last = x + scale * self.linear(path + "down_proj", up.relu_().square_())
        out = x.new_zeros((*self._ids.shape, x.shape[-1]))
        out[torch.arange(len(x), device=x.device), self._marks[:, 0]] = last
        return out

    def layer(self, x, j, cond=None):
        if j not in (50, 51):
            return super().layer(x, j, cond)
        # Equal's plain arm is the 42-only rule. Never bypass a delayed
        # layer-50 write, a final-state probe, or another whole-sequence API.
        plain_rule = (
            self._equal_rows is not None
            and self._held is None
            and self._edit == (42, "gated", False)
        )
        if (
            not self._active
            or (self._recall_request is None and not plain_rule)
            or self.backend is not parallel
            or self.end > 50
            or cond is None
            or self._routing is not None
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cpu")
            or len(self.c["layer_types"]) != 52
            or tuple(self.c["layer_types"][50:]) != ("linear_attention", "mlp")
        ):
            return super().layer(x, j, cond)
        if j == 50:
            return self._read_last(x, cond)
        return self._terminal_mlp(x, cond)
