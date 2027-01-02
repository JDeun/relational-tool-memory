import json

import rtm_repair_memodaydory_birchmistloon as base
import rtm_repair_memodaydory_cedarheathibis as order
import torch
from rtm_repair_memodaydory_birchmistloon import close, divide

SEEDS = range(418501001, 418501009)


def latent(q, l, v, part):
    # n x history x state x wire x bit
    detail = l.sum(2).unsqueeze(3) * v
    weighted = detail * q[:, :, None, None, None]
    pair = weighted.sum(1)
    profile = pair.sum(3)
    m = profile.sum(1)

    def residual(p):
        mass = p.sum(-1)
        frac = divide(p[..., 0].sum(-1, keepdim=True), mass.sum(-1, keepdim=True))
        return p[..., 0] - frac * mass

    signal = residual(pair)
    if part != "both":
        inner = residual(weighted).sum(1)
        signal = inner if part == "within" else signal - inner
    close(signal.sum(2), torch.zeros_like(signal[:, :, 0]))
    return torch.cat(
        (m, divide(signal, m[:, None, :]).flatten(1), q.new_ones((len(q), 2))), 1
    )


def median461(m, coeff):
    # Equal scores form one indivisible group with shared allocation.
    key = (coeff * 1.0e8).round()
    weights = m[:, None, None, :]
    a = key[:, :, :, None]
    b = key[:, :, None, :]
    less = ((b < a) * weights).sum(3)
    ties = ((b == a) * weights).sum(3)
    result = divide(2 * less + ties - 1.0, ties).clamp(-1.0, 1.0)
    result = torch.where((ties > 0) & (m[:, None, :] > 0), result, 0.0)
    close((result * m[:, None, :]).sum(2), torch.zeros_like(result[:, :, 0]))
    return result


def pair461(b, f, m, coeff, sign):
    h = median461(m, coeff)
    kappa = 1.0 - f.sum(2)
    align = torch.where(kappa.abs() > 1.0e-10, kappa.sign(), 0.0)
    c = b.min(2).values
    z = sign * align[:, :, None] * c[:, :, None] * h
    adj = torch.stack((z, -z), 3)
    target = m[:, None, :, None] * (1 + divide(adj, b[:, :, None, :]))
    close(target.sum(2), torch.ones_like(b))
    close((target * b[:, :, None, :]).sum(3), m[:, None, :] * b.sum(2, keepdim=True))
    assert target.min() >= -1e-12
    return target


class Policy(base.Policy):
    name = "residual"

    def __init__(self, part="both"):
        self.part = part

    def trust(self, q, l, v):
        return latent(q, l, v, self.part)

    def previous(self):
        return {
            "centered": base.Policy(),
            "ordered": order.Policy(),
            "within": Policy("within"),
            "between": Policy("between"),
        }

    def propose(self, after, f, m, coeff, sign, scale, lag, s):
        b = after.sum(1)
        rate = divide((after * f[..., None]).sum(1), b)
        return pair461(b, rate, m, coeff, sign)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
