"""Compare recent, archive and pre-record support using only the basic observation."""

import json

import rtm_repair_memodaydory_orchidpinewren as stage
import torch
from rtm_repair_memodaydory_hawthornbaykite import MASS

SEEDS = range(390501001, 390501009)


class Switch(stage.Return):
    name = "switch"

    def move(self, previous, origin, basic, h, reverse=False):
        # Resolve ties without consulting the extra response.
        base = origin.new_tensor(MASS)
        prefer_base = ((base - origin) * basic).sum(-1, keepdim=True) > 1.0e-10
        target = torch.where(prefer_base, base, origin)
        improve = ((target - previous) * basic).sum(-1, keepdim=True) > 1.0e-10
        return super().move(previous, target, basic, h * improve, reverse)


def study(seeds):
    return stage.study(seeds, Switch())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
