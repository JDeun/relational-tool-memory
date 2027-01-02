"""Separate weak conflict, strong reversal and confirmation when revising a record."""

import json

import rtm_repair_memodaydory_baywoodwarbler as base
import torch

SEEDS = range(380501001, 380501009)


class Conflict(base.Group):
    name = "conflict"

    def select(self, before, after):
        if self.early:
            return before
        u, v = before[:, 0], after[:, 0]
        a, b = v * (1 - u), u * (1 - v)
        assert (a + b > 0).all()
        changed = (u >= 0.5) != (v >= 0.5)
        strong = (a >= 3 * b) | (b >= 3 * a)
        oppose = (u - 0.5) * (v - u) < 0
        trust = torch.where(
            changed,
            torch.where(strong, a / (a + b), 0.5),
            torch.where(oppose, (v + 0.5) / 2, v),
        )
        if self.reverse:
            trust = 1 - trust
        rest = base.normalize(after[:, 1:])
        chosen = torch.cat([trust[:, None], rest * (1 - trust[:, None])], 1)
        assert chosen.min() >= 0 and (chosen.sum(1) - 1).abs().max() < 1.0e-10
        return chosen


def study(seeds):
    return base.study(seeds, Conflict())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
