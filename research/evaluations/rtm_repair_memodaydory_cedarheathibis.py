import json

import rtm_repair_memodaydory_birchmistloon as base
import torch
from rtm_repair_memodaydory_birchmistloon import close, divide

SEEDS = range(418301001, 418301009)


def intervals461(x, m):
    key = (x * 1.0e7).round()
    low = ((key[:, None, :] < key[:, :, None]) * m[:, None, :]).sum(2)
    width = ((key[:, None, :] == key[:, :, None]) * m[:, None, :]).sum(2)
    return low, width


def order461(b, rate, m, r, sign):
    lo, span = intervals461(rate, b)
    start, total = intervals461(r * sign[:, 0, :], m)
    left = torch.maximum(lo[:, :, None], start[:, None, :])
    right = torch.minimum((lo + span)[:, :, None], (start + total)[:, None, :])
    overlap = (right - left).clamp_min(0.0)
    proposal = divide(overlap, span[:, :, None]) * divide(m, total)[:, None, :]
    z = proposal.sum(2, keepdim=True)
    use = (b[:, :, None] > 1.0e-12) & (sign != 0) & (z > 0.0)
    target = torch.where(use, divide(proposal, z), m[:, None, :])
    close(target.sum(2), torch.ones_like(b))
    close((target * b[:, :, None]).sum(1), m)
    return target


class Policy(base.Policy):
    name = "ordered"

    def previous(self):
        return {"centered": base.Policy()}

    def propose(self, after, f, m, coeff, sign, scale, lag, s):
        b = after.sum(1).flatten(1)
        rate = divide((after * f[..., None]).sum(1).flatten(1), b)
        r = base.relation_score(coeff, scale, lag, s)
        return order461(b, rate, m, r, sign).unflatten(1, (2, 2)).transpose(2, 3)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
