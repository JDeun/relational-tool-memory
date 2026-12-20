"""R5629/30. Differentiable FP64 writes into the frozen R5576/77 last block."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_cross_read as read
import torch

from research.runtime.rtm_wide_interaction import controls, interaction, triple

KINDS = read.KINDS


def joint(x):
    both, old, relation, empty = x.chunk(4)
    return (both - old) - (relation - empty)


def maximum(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("Nonfinite read")
    return float(abs(x).max())


class Live:
    """One frozen reader per process. Use serially for temporary attention hooks."""

    def __init__(self, name, model, out):
        if name not in ("qwen", "gemma"):
            raise ValueError("Unknown backbone")
        start = perf_counter()
        torch.set_num_threads(4)
        self.name = name
        self.gemma = name == "gemma"
        r, net, self.mapped, self.revision = (
            read.gemma_reader(model, out) if self.gemma else read.qwen_reader(model)
        )
        self.reader, self.net = r, net
        self.block = r.block if self.gemma else r.base.last.block
        source = r if self.gemma else r.base.net
        self.ordinary = source.ordinary
        self.model = source.model
        for module in (self.model, self.block):
            module.eval().requires_grad_(False)
        self.mass = r.mass if self.gemma else r.base.mass
        self._frozen()
        with torch.no_grad():
            self.before = self.ordinary().detach().clone()
            if self.before.shape[0] != 6 or not self.before.isfinite().all():
                raise ValueError("Expected six finite ordinary prompts")
            norms, _ = read.calibrate(net, self.gemma)
        self.rms = dict(zip(KINDS, map(float, norms[1:]), strict=True))
        if not all(np.isfinite(v) and v > 0 for v in self.rms.values()):
            raise ArithmeticError("Invalid frozen calibration")
        self.timing = {k: {"calls": 0, "rows": 0, "seconds": 0.0} for k in KINDS}
        self.init_seconds = perf_counter() - start

    def _frozen(self):
        for module in (self.model, self.block):
            if module.training or any(
                p.requires_grad or p.grad is not None for p in module.parameters()
            ):
                raise RuntimeError("Backbone must remain frozen")
        if any(
            x.requires_grad
            for x in (self.mass, self.net.basis, self.net.projected, self.net.empty)
        ):
            raise RuntimeError("Frozen prefix retains a graph")

    def _gemma_hidden(self, y):
        # Equivalent to Reader.cached. An explicit replacement avoids retaining
        # call arguments and graphs in mock call histories during backprop.
        r = self.reader

        def fixed_attention(*_args, **_kwargs):
            return y[:, None], None

        with patch.object(self.block.self_attn, "forward", fixed_attention):
            h = self.block(
                r.x[:, -1:].expand(len(y), -1, -1),
                per_layer_input=r.kw["per_layer_input"][:, -1:],
            )
        return self.net._output(h)

    def _raw(self, z, kind):
        if kind == "write":
            return z.flatten(1)
        x = triple(z)
        # WideInteraction.read and GemmaCrossRead.read disable gradients.
        # Only their differentiable primitives are used on the learning path.
        if kind == "hidden" and not self.gemma:
            return interaction(self.net.logits(x), self.net.empty)[:, 4:]
        a = torch.expm1(4 * x.tanh()) * self.mass
        coeff = (a / (1 + a.sum(-1, keepdim=True))).flatten(1)
        if kind == "coefficients":
            return interaction(coeff, 0.0)
        if self.gemma:
            y = self.reader.origin + coeff @ self.reader.dictionary
            if kind == "hidden":
                return interaction(self._gemma_hidden(y), self.net.empty)
            return interaction(self.net._residual(y), self.net.pre_empty)
        return interaction(coeff, 0.0) @ self.net.projected

    @staticmethod
    def _validate(z):
        if (
            z.ndim != 3
            or not len(z)
            or z.shape[1:] != (8, 2)
            or z.device.type != "cpu"
            or z.dtype != torch.float64
            or not z.isfinite().all()
        ):
            raise ValueError("Expected nonempty finite CPU FP64 [N,8,2] writes")

    def features(self, z, kind):
        """Return [N,16] divided by this feature's own synthetic calibration RMS."""
        if kind not in KINDS:
            raise ValueError("Unknown feature type")
        start = perf_counter()
        self._validate(z)
        result = self._raw(z, kind) / self.rms[kind]
        if result.shape != (len(z), 16) or not result.isfinite().all():
            raise ArithmeticError("Invalid frozen projection")
        timing = self.timing[kind]
        timing["seconds"] += perf_counter() - start
        timing["rows"] += len(z)
        timing["calls"] += 1
        return result

    @torch.no_grad()
    def _full(self, z):
        r, net = self.reader, self.net
        captured = []

        def residual(_module, inputs):
            captured.append(inputs[0][:, -1] @ net.basis)

        if self.gemma:
            original = r.output

            def extended(h):
                return torch.cat((original(h), net._output(h)), -1)

            replace = patch.object(r, "output", extended)
            layer = self.block.pre_feedforward_layernorm
            cached = net.read(z)
            old, scale = net.legacy(z), r.scale
        else:
            replace = patch.object(r, "head", net.head)
            layer = self.block.post_attention_layernorm
            old, hidden = net.read(z)
            scale = net.scale
            cached = dict(
                zip(
                    KINDS, (hidden, *controls(z, self.mass, net.projected)), strict=True
                )
            )
        full_input = torch.cat((triple(z), torch.zeros_like(z)))
        with replace, layer.register_forward_pre_hook(residual):
            full = r.full(full_input)
        if len(captured) != 1 or full.shape != (len(full_input), 20):
            raise ArithmeticError("Invalid full-block replay")
        wide = joint(full)
        words = wide[:, :4]
        legacy = maximum((words - words.mean(-1, keepdim=True)) / scale - old)
        return cached, {"hidden": wide[:, 4:], "preMLP": joint(captured[0])}, legacy

    @torch.inference_mode(False)
    @torch.enable_grad()
    def _gradient(self, z, kind):
        # Check each input arm separately. Include a nonzero probe even for
        # all-zero initial states, where the joint response can be stationary.
        rng = torch.Generator().manual_seed(562901)

        def random(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        x = torch.cat((z[:1].detach(), 0.1 * random(1, 8, 2))).requires_grad_()
        weight = random(2, 16)
        weight /= weight.norm(dim=1, keepdim=True)
        out = self._raw(x, kind) / self.rms[kind]
        g = torch.autograd.grad((out * weight).sum(), x)[0]
        direction = random(*x.shape)
        direction /= direction.norm(dim=1, keepdim=True)
        auto = (g * direction).sum(1)
        with torch.no_grad():
            step = 1e-3
            delta = direction[None] * torch.eye(2, dtype=x.dtype)[:, None, None, :]
            shifts = x.new_tensor([-2, -1, 1, 2])[:, None, None, None, None]
            probes = x + step * shifts * delta
            values = self._raw(probes.reshape(-1, 8, 2), kind).reshape(4, 2, 2, 16)
            scores = (values * weight).sum(-1) / self.rms[kind]
            finite = (scores[0] - 8 * scores[1] + 8 * scores[2] - scores[3]).T / (
                12 * step
            )
            relative = maximum((auto - finite) / auto.abs().clamp_min(1))
            norms = g.square().sum((0, 1)).sqrt()
            if relative >= 1e-5 or (norms <= 0).any():
                raise ArithmeticError(
                    f"Invalid {kind} input gradient, error {relative}"
                )
            return {
                "relative": relative,
                "norm": norms.tolist(),
                "autograd": auto.tolist(),
                "finite": finite.tolist(),
            }

    @torch.no_grad()
    def finish(self, z):
        """Audit a small sample. Timings exclude calibration, backward and audits."""
        self._validate(z)
        if len(z) > 8:
            raise ValueError("Use at most eight audit rows")
        start = perf_counter()
        cached, full, legacy = self._full(z)
        raw = {k: self._raw(z, k) for k in KINDS}
        result = {"legacy": legacy}
        checks = [legacy]
        for label, reference in (("cache", cached), ("full", full)):
            errors = {k: maximum(raw[k] - value) for k, value in reference.items()}
            checks.extend(errors.values())
            result[label + "Raw"] = errors
            result[label + "Normalized"] = {
                k: v / self.rms[k] for k, v in errors.items()
            }
        off, normalized = {}, {}
        for key, mask in (("experienceOff", [0, 1]), ("relationOff", [1, 0])):
            reduced = z * z.new_tensor(mask)
            errors = {k: maximum(self._raw(reduced, k)) for k in KINDS[:3]}
            off[key] = max(errors.values())
            normalized[key] = max(v / self.rms[k] for k, v in errors.items())
        result.update(offRaw=off, offNormalized=normalized)
        scaled = [
            v
            for k in ("cacheNormalized", "fullNormalized", "offNormalized")
            for v in result[k].values()
        ]
        if max(*checks, *off.values()) >= 1e-8 or max(scaled) >= 1e-7:
            raise ArithmeticError(result)
        result["gradient"] = {k: self._gradient(z, k) for k in KINDS}
        self._frozen()
        after = self.ordinary()
        if (
            self.before.shape != after.shape
            or self.before.dtype != after.dtype
            or not torch.equal(
                self.before.contiguous().view(torch.uint8),
                after.contiguous().view(torch.uint8),
            )
        ):
            raise ArithmeticError("Ordinary logits changed")
        return {
            **result,
            "backbone": self.name,
            "revision": self.revision,
            "mapped": self.mapped,
            "ordinary": [6, 0],
            "rms": self.rms.copy(),
            "calibration": read.CALIBRATION,
            "timing": {k: v.copy() for k, v in self.timing.items()},
            "hiddenBlockRows": 3 * self.timing["hidden"]["rows"],
            "initSeconds": self.init_seconds,
            "auditSeconds": perf_counter() - start,
            "threads": torch.get_num_threads(),
        }
