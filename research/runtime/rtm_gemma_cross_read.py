"""Paired Gemma 4 E2B reads from a frozen current_alarm_port.Reader."""

from unittest.mock import patch

import torch

from .rtm_wide_interaction import basis, controls, interaction, triple


class GemmaCrossRead:
    """Raw FP64 projections. Use one frozen reader and prefix, serially.

    The caller checks ordinary logits and calibrates RMS on synthetic probes.
    Gemma applies a normalization to the attention output before adding the
    residual. The pre-MLP control includes this operation at each corner.
    """

    @torch.no_grad()
    def __init__(self, reader):
        if not reader.gemma or reader.heads != 8 or tuple(reader.positions) != (4, 8):
            raise ValueError("Expected Gemma E2B and the frozen two-record prompt")
        self.reader = reader
        self.basis = basis(reader.dictionary)
        self.projected = reader.dictionary @ self.basis
        width = self.basis.size(0)
        if reader.x.ndim != 3 or reader.x.size(1) <= max(reader.positions):
            raise ValueError("Missing frozen prefix")
        for x, shape in (
            (reader.x, (1, reader.x.size(1), width)),
            (reader.head, (4, width)),
            (reader.origin, (1, width)),
            (reader.mass, (1, 8, 2)),
        ):
            if x.shape != shape or x.dtype != torch.float64 or not x.isfinite().all():
                raise ValueError("Unexpected Gemma reader tensors")
        if (reader.mass <= 0).any() or (reader.mass.sum(-1) >= 1).any():
            raise ValueError("Invalid attention mass")
        empty = reader.mass.new_zeros(1, 8, 2)
        self.empty = self._hidden(empty)
        self.pre_empty = self._residual(reader.origin)

    def _residual(self, y):
        r = self.reader
        post = r.block.post_attention_layernorm(y[:, None])[:, 0]
        return (r.x[:, -1] + post) @ self.basis

    def _output(self, h):
        # The vocabulary softcap and centering have no role in this projection.
        return self.reader.norm(h[:, -1]) @ self.basis

    def _hidden(self, z):
        with patch.object(self.reader, "output", self._output):
            return self.reader.cached(z)

    @torch.no_grad()
    def read(self, z):
        r = self.reader
        x = triple(z)
        if not len(x):
            raise ValueError("Empty batch")
        a = torch.expm1(4 * x.tanh()) * r.mass
        c = (a / (1 + a.sum(-1, keepdim=True))).flatten(1)
        y = r.origin + c @ r.dictionary
        return {
            "hidden": interaction(self._hidden(x), self.empty),
            "preMLP": interaction(self._residual(y), self.pre_empty),
            "coefficients": interaction(c, 0.0),
            "write": z.detach().flatten(1),
        }

    @staticmethod
    def _joint(values):
        a, b, c, d = values.chunk(4)
        return (a - b) - (c - d)

    def _words(self, values):
        out = self._joint(values)
        return (out - out.mean(-1, keepdim=True)) / self.reader.scale

    @torch.no_grad()
    def legacy(self, z):
        """The four centered vocabulary interactions for archived probe checks."""
        corners = torch.cat((triple(z), torch.zeros_like(z)))
        return self._words(self.reader.cached(corners))

    @torch.no_grad()
    def audit(self, z):
        """Replay a small probe with real attention and the original prefix."""
        r = self.reader
        fast = self.read(z)
        corners = torch.cat((triple(z), torch.zeros_like(z)))
        original = r.output
        residuals = []

        def extended(h):
            return torch.cat((original(h), self._output(h)), -1)

        def capture(_layer, args):
            residuals.append(args[0][:, -1] @ self.basis)

        with (
            patch.object(r, "output", extended),
            r.block.pre_feedforward_layernorm.register_forward_pre_hook(capture),
        ):
            full = r.full(corners)
        if len(residuals) != 1 or full.shape != (len(corners), 20):
            raise ValueError("Unexpected Gemma full-prefix read")
        words = r.cached(corners)
        _, coeff, _ = controls(z, r.mass, self.projected)

        def maximum(x):
            if not x.isfinite().all():
                raise ValueError("Nonfinite Gemma comparison")
            return float(x.abs().max())

        result = {
            "hidden": maximum(self._joint(full[:, 4:]) - fast["hidden"]),
            "preMLP": maximum(self._joint(residuals[0]) - fast["preMLP"]),
            "vocab": maximum(full[:, :4] - words),
            "legacy": maximum(self._words(full[:, :4]) - self._words(words)),
            "coefficients": maximum(coeff - fast["coefficients"]),
        }
        for key, mask in (("experienceOff", [0, 1]), ("relationOff", [1, 0])):
            reduced = self.read(z * z.new_tensor(mask))
            result[key] = max(
                maximum(reduced[k]) for k in ("hidden", "preMLP", "coefficients")
            )
        return result
