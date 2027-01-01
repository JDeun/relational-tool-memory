"""Keep the independent interaction coefficient of each incoming bit."""

import json

import rtm_repair_memodaydory_goldbirchrail as base
import torch

SEEDS = range(428301001, 428301009)


class Common(base.Signed):
    name = "same_bits"

    def coefficients(self, goal, low, high):
        value = goal.mean(-1).clamp(min=low.amax(-1), max=high.amin(-1))
        return torch.stack([value, value], -1)


class Free(base.Signed):
    name = "independent_bits"

    def coefficients(self, goal, low, high):
        return goal.clamp(min=low, max=high)

    def variants(self):
        return {"opposite_bits": base.Signed(), "same_bits": Common()}


def study(seeds):
    return base.study(seeds, Free())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
