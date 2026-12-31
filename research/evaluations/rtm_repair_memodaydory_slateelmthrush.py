"""Keep a runner-up if the cost-sensitive choice has limited support."""

import json

import rtm_repair_memodaydory_hawthornbaykite as base
import torch

SEEDS = range(374301001, 374301009)


def top(q, flat=False):
    x = base.one(base.best(q), q)
    y = base.one(base.best(q - 2 * x), q)
    return base.normalize((x + y) * (torch.ones_like(q) if flat else q))


class Second(base.Decision):
    name = "pair"

    def select(self, before, after):
        k = base.choice(after)
        return torch.where(
            after.gather(-1, k[..., None]) >= 0.75, base.one(k, after), top(after)
        )

    def controls(self, before, after):
        result = super().controls(before, after)
        result["hard_pre"] = result["pre"]
        result.update(
            hard=base.one(base.choice(after), after),
            pre=self.select(before, before),
            two=top(after),
            flat_two=top(after, True),
        )
        return result


def study(seeds):
    return base.study(seeds, Second())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
