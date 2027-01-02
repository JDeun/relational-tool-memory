"""Amplify small transition signals and freeze an unscaled counterfactual before scoring."""

import json

import rtm_repair_memodaydory_sunbrookmerlin as base
import torch

SEEDS = range(396501001, 396501009)


def scale(h):
    return 0.5 * h / (h.square() + 0.0001).sqrt()


class Saturated(base.Oriented):
    name = "saturated"
    shadow = None

    def bias(self, rule, t, calls, h, info, alpha):
        return super().bias(rule, t, calls, scale(h), info, alpha)

    def learn(self, x, tables, gold):
        result = super().learn(x, tables, gold)
        self.shadow = []
        return result

    def panel(self, data, core, start, calls):
        table = super().panel(data, core, start, calls)
        if self.shadow is None:
            return table
        # Only the four evaluation plans. No unscaled results enter either selector.
        reference = base.Oriented()
        reference.weights = self.weights
        limit = (
            torch.tensor([c[0] for c in calls])[:, None] >= torch.arange(20)[None, :]
        )
        checks = []
        for j, g in enumerate((base.model.TWO, base.model.JOINT)):
            rows = []
            for k in (2, 4):
                rule = torch.full((len(calls),), k, dtype=torch.long)
                value = reference.play(data, core, start, g, calls, rule)[0]
                base.model.rank(value)
                base.model.checked(value[limit], table[:, j, k][limit])
                rows.append(value)
            checks.append(torch.stack(rows, 1))
        self.shadow.append({"calls": calls, "panel": torch.stack(checks, 1).tolist()})
        return table


def study(seeds):
    policy = Saturated()
    z = base.model.study(seeds, policy)
    assert tuple(base.model.ARMS[:4]) == tuple(base.model.PLANS)
    assert len(policy.shadow) == 4
    z["shadow"] = dict(zip(base.model.PLANS, policy.shadow, strict=True))
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
