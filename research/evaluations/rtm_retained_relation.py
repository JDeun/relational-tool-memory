"""Keep the pre-change relation posterior intact across a temporary change."""

from collections import defaultdict
from itertools import product

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_experience_trust as trust
import rtm_temporary_shift as replay
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_memory import RevisionWeights

GRID = tuple(product((32, 64, 128), (8, 16, 32)))


def retained(first, prior, logs, grid=GRID):
    """Forward algorithm for a single possible A to B to A excursion."""
    n = len(grid)
    enter, leave = first.new_tensor(grid).reciprocal().T
    a = first.expand(n, -1)
    b = first.new_zeros((n, len(first), len(prior)))
    back = torch.zeros_like(a)
    distributions, changes = [], []
    for likelihood in logs.exp():
        distributions.append(a + back + b.sum(1))
        # While B is active, the first dimension of each joint table preserves A.
        a = a * likelihood
        b = b * likelihood[None, None, :]
        back = back * likelihood
        total = (a + back + b.sum(1)).sum(-1)
        changes.append(b.sum((1, 2)) / total)
        a = a / total[:, None]
        b = b / total[:, None, None]
        back = back / total[:, None] + leave[:, None] * b.sum(2)
        b = (1 - leave[:, None, None]) * b + (enter[:, None] * a)[:, :, None] * prior
        a = (1 - enter[:, None]) * a
    estimates = torch.stack(distributions, dim=1)
    torch.testing.assert_close(estimates.sum(-1), torch.ones_like(estimates[:, :, 0]), rtol=0, atol=1e-12)
    return estimates, torch.stack(changes, dim=1)


def predict(weights, history, inputs, grid=GRID):
    joint, logs = trust.observations(weights, inputs)
    first = weights.posterior(history[:1])[0]
    states, changes = retained(first, weights.prior, logs, grid)
    original = trust.update(first, logs)
    modes = trust.forecasts(joint, torch.cat((original[None], states)))
    keys = ["online", *(f"retain{a}-{b}" for a, b in grid)]
    return dict(zip(keys, modes, strict=True)), changes


def report(weights, cohorts):
    output = {}
    for condition in ("stable", "temporary"):
        losses = defaultdict(list)
        for groups in cohorts:
            for index in range(len(groups)):
                history, rows = replay.replace_section(groups, index, change=condition == "temporary")
                predictions, _ = predict(weights, history, [r[:4] for r in rows])
                labels = torch.tensor([r[4] for r in rows])
                for name, modes in predictions.items():
                    losses[name].append((modes[:, 1::2].sum(-1) - labels).square())
        sections = {"all": slice(None), "start": slice(24), "change": slice(24, 40), "return": slice(40, None)}
        output[condition] = {
            name: {k: float(torch.stack(values)[:, region].mean()) for k, region in sections.items()}
            for name, values in losses.items()
        }
    return output


if __name__ == "__main__":
    torch.set_num_threads(1)
    weights = RevisionWeights.load(plan.WEIGHTS)
    dev = report(weights, [early.histories(r) for r in (669, 677)])
    eligible = [k for k in dev["stable"] if k != "online" and replay.gaps(dev, k)["stable"]["all"] >= -0.002]
    selected = min(eligible, key=lambda k: (dev["temporary"][k]["all"], k)) if eligible else None
    test = report(weights, [early.histories(679)])
    gains = replay.gaps(test, selected) if selected else None
    passed = bool(
        gains
        and gains["stable"]["all"] >= -0.002
        and gains["temporary"]["all"] >= 0.002
        and min(gains["temporary"][k] for k in ("change", "return")) >= 0
    )
    print_report(
        {
            "run": 695,
            "development": dev,
            "selected": selected,
            "replay": test,
            "gains": gains,
            "replayPass": passed,
            "uniqueDevelopmentCases": 2048,
            "uniqueReplayCases": 1024,
        }
    )
