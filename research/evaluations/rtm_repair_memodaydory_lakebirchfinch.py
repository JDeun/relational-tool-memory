import json

import rtm_repair_memodaydory_oakplainmartin as base

SEEDS = range(410501001, 410501009)


class Policy(base.Policy):
    """Remove a fixed mass from the least reliable causes, sharing tied ranks."""

    name = "ordered"

    def trust(self, before, after, modes):
        raw = base.reliability(after, modes)
        return (raw * 1.0e8).round() / 1.0e8

    def remove(self, p, r, rho):
        # For each target cause, sum the mass of strictly lower and equal ranks.
        rank = r.flatten(1)
        low = rank[:, None, :] < rank[:, :, None]
        tied = rank[:, None, :] == rank[:, :, None]
        parts = p.flatten(2)
        used = (low.to(p.dtype) @ parts).view_as(p)
        group = (tied.to(p.dtype) @ parts).view_as(p)
        fraction = base.divide((rho - used).clamp_min(0), group).clamp_max(1.0)
        return p * fraction


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
