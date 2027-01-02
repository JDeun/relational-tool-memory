"""Read two independent source values using the change of attention odds."""

from copy import copy
from time import perf_counter

import torch
from rtm_repair_relay_reader import Relay


def log_odds(mass):
    z = (mass.double() + 1e-12).log()
    return z[:, 0] - z[:, 1]


def gate(mass, base):
    return torch.tanh(0.5 * (log_odds(mass) - log_odds(base)))


def unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Degenerate direction")
    return x / norm


def orthogonal(route, answer):
    v = unit(answer.double())
    a = route.double()
    return unit(a - v * (v * a).sum(-1, keepdim=True)).to(route)


def diff(q):
    return q[:, 0] - q[:, 1]


class Pivot(Relay):
    """Aggregate only the memory values. Leave native attention output intact."""

    def mix(self, mass):
        z = gate(mass, self.reference)
        return torch.stack((1 + z, 1 - z), 1).to(mass) * 0.5

    def expanded(self, n):
        """Replicate immutable prefix inputs, never share per-row query computations."""
        if n < 1:
            raise ValueError("Invalid replay width")

        def expand(x):
            if x is None:
                return None
            if x.size(0) == 1 and len(self.x) > 1:
                return x
            return x.repeat_interleave(n, dim=0)

        other = copy(self)
        for name in ("x", "_residual", "_k", "_v", "_row", "mask", "reference"):
            setattr(other, name, expand(getattr(self, name)))
        other._ple = {k: expand(v) for k, v in self._ple.items()}
        if not all(v.size(0) in (1, len(self.x)) for v in self._rope):
            raise ValueError("Unsupported position layout")
        other._rope = tuple(expand(v) if v.size(0) > 1 else v for v in self._rope)
        return other


@torch.enable_grad()
def prepare(reader, f, order):
    """Differentiate once at the origin and once after the query write."""
    r = torch.zeros_like(reader.x, requires_grad=True)
    e = r.new_zeros((len(r), 2, reader.heads, reader.width), requires_grad=True)
    ones = torch.ones_like(e[..., 0])
    off, m0, _ = reader.read(r, e, fixed=ones)
    ar, ae = torch.autograd.grad(diff(off).sum(), (r, e), retain_graph=True)
    v = (
        unit(ae[:, 0])
        * (1 - 2 * order)[:, None, None]
        * (0.05 * reader.value_scale[:, :, None])
    )
    weight = (ae[:, 0].double() * v.double()).sum(-1).abs()
    (route,) = torch.autograd.grad((weight * log_odds(m0)).sum(), r)
    vec = orthogonal(route, ar)
    shift = vec * (0.05 * reader.x.norm(dim=-1) * torch.tanh(2 * f).to(vec))[:, None]
    reader.reference = m0.detach()
    empty, m1, _ = reader.read(shift, e, fixed=ones)
    (g,) = torch.autograd.grad(diff(empty).sum(), e)
    return (
        shift,
        v,
        {
            "massBase": m0.detach(),
            "massRead": m1.detach(),
            "off": off.detach(),
            "empty": empty.detach(),
            "alpha": gate(m1.detach(), m0.detach()),
            "derivative": (g[:, 0].double() * v.double()).sum(-1),
            "orthogonality": (unit(ar.double()) * vec.double()).sum(-1).abs(),
            "relationRatio": shift.norm(dim=-1) / reader.x.norm(dim=-1),
            "valueRatio": v.norm(dim=-1) / reader.value_scale,
        },
    )


def values(v, parts):
    """Source 0 votes for canonical option 0. Source 1 has opposite polarity."""
    if parts.shape[-2:] != (2, 2) or parts.ndim != 4 or parts.shape[0] != len(v):
        raise ValueError("Expected batch, histories, sources and channels")
    return (parts.sum(-1) * parts.new_tensor([1, -1]))[..., None, None].to(v) * v[
        :, None, None
    ]


@torch.no_grad()
def read_bank(reader, r, v, parts, width=8):
    # Each of the six counterfactuals uses the same unmodified query cache.
    b, n = parts.shape[:2]
    if n % width:
        raise ValueError("Use a divisor of the number of paths")
    slot = reader.expanded(width)
    moved = r.repeat_interleave(width, dim=0)
    fixed = torch.full(
        (len(moved), 2, reader.heads), 0.5, dtype=r.dtype, device=r.device
    )

    timing = []

    def apply(x, shift=moved, freeze=None):
        start = perf_counter()
        ret = slot.read(shift, x.flatten(0, 1), fixed=freeze)[0].reshape(b, width, 2)

        timing.append(perf_counter() - start)
        return ret

    result = []
    for h in parts.split(width, dim=1):
        full = values(v, h)
        episode = values(v, h * h.new_tensor([1, 0]))
        relation = values(v, h * h.new_tensor([0, 1]))
        actual = apply(full)
        no_first = apply(full, torch.zeros_like(moved))
        constant = apply(full, freeze=fixed)
        ep = apply(episode)
        rel = apply(relation)
        corrupt = h.clone()
        corrupt[:, :, 0] *= -1
        bad = apply(values(v, corrupt))
        corrupt[:, :, 0] *= -1
        restored = apply(values(v, corrupt))
        result.append(
            torch.stack((actual, no_first, constant, ep, rel, bad, restored), dim=1)
        )
    return torch.cat(result, dim=2), torch.tensor(timing, dtype=torch.float64).reshape(
        -1, 7
    ).sum(0)
