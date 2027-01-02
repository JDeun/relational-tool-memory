"""Allocate the verified wire scores to the actual post-transition bit masses."""

import json

import rtm_repair_memodaydory_saffronlakewren as base
import torch
from rtm_repair_memodaydory_firhavenlark import close, divide

SEEDS = range(422301001, 422301009)


def quantile_route463(mass, m, coeff, sign):
    # Separate two bit allocations for each state. Rank the verified wire residual.
    total = mass.sum(2, keepdim=True)
    prop = divide(mass, total)
    weight = m[:, None, :]
    keys = (coeff * 1.0e8).round() * sign.sign()
    high = ((keys[:, :, :, None] < keys[:, :, None, :]) * weight[:, :, None, :]).sum(3)
    low = ((keys[:, :, :, None] > keys[:, :, None, :]) * weight[:, :, None, :]).sum(3)
    tied = ((keys[:, :, :, None] == keys[:, :, None, :]) * weight[:, :, None, :]).sum(3)

    # Use each tail directly, avoiding cancellation in rare-bit allocations.
    def tail(p, used):
        share = divide((p - used).clamp_min(0.0), tied).clamp_max(1.0)
        dest = weight * share
        norm = dest.sum(2, keepdim=True)
        return torch.where((p > 1.0e-12) & (norm > 0.0), divide(dest, norm), weight)

    pair = torch.stack((tail(prop[:, :, :1], high), tail(prop[:, :, 1:], low)), 3)
    common = weight[:, :, :, None]
    result = common + sign.abs().unsqueeze(3) * (pair - common)
    close(result.sum(2), torch.ones_like(mass))
    close((result * mass[:, :, None, :]).sum(3), total * weight)
    return result


def fixed_controls(rule, key, data, core, when, u, w, r, pred):
    schedule = base.broadcast(r, 20)
    prefix = pred["memory"]
    pred[key] = base.propagated(rule, core, data, when, prefix, u, w, schedule)[0]
    prod = u.unsqueeze(3) * w.unsqueeze(1)
    pred["single_" + key] = base.dense_path(
        rule, core, data, when, prefix, prod, schedule, single=True
    )


class Policy(base.Policy):
    name = "quantile"
    post = staticmethod(quantile_route463)

    def controls(self, core, data, when, u, w, r, small, full, pred):
        fixed_controls(base.Policy(), "median", data, core, when, u, w, r, pred)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
