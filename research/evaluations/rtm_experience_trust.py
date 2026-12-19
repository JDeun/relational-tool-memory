"""Score experience trust with partial masks and no feedback from held outcomes."""

from collections import defaultdict

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_revision_prior_shift as shift
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_memory import ADDRESSES, MASKS, RevisionWeights

RULES = ("onlineHard", "mix1", "mix4", "mix16")


def observations(weights, inputs):
    """Only public gate, route and signed non-target masks enter the memory."""
    gates, routes, targets, states = map(torch.tensor, zip(*inputs, strict=True))
    known, seen = states.unbind(-1)
    assert not ((known >> targets[:, None]) & 1).any()
    assert not (seen & ~known).any()
    allowed = (known[..., None] & MASKS) == seen[..., None]
    by_path = weights.models[0].permute(2, 0, 1, 3)[gates] * allowed[:, :, None, :]
    likelihoods = by_path.sum(-1)
    assert (likelihoods > 0).all()
    rows = torch.arange(len(inputs))
    own = by_path[rows, routes] * likelihoods[rows, 1 - routes, :, None]
    joint = own.gather(2, ADDRESSES[targets, None, :].expand_as(own))
    return joint, likelihoods.log().sum(1)


def update(first, logs):
    # At step i only the strictly preceding i observations have changed the prior.
    prefix = torch.cat((torch.zeros_like(logs[:1]), logs[:-1].cumsum(0)))
    return (first.log() + prefix).softmax(-1)


def policies(base, relative):
    alternative = base * relative
    ratio = alternative.sum(-1, keepdim=True)
    transferred = alternative / ratio
    keep = ratio >= 2
    hard = torch.where(keep, transferred, base)
    result = {
        "static": base[:1].expand_as(base),
        "staticTransfer": transferred[:1].expand_as(base),
        "staticHard": hard[:1].expand_as(base),
        "online": base,
        "onlineTransfer": transferred,
        "onlineHard": hard,
        "fixedHalf": 0.5 * (base + transferred),
    }
    for scale in (1, 4, 16):
        result[f"mix{scale}"] = (base * scale + alternative) / (scale + ratio)
    return result, ratio.squeeze(-1)


def forecasts(joint, posterior):
    masses = torch.bmm(posterior.transpose(0, 1), joint).transpose(0, 1)
    return masses / masses.sum(-1, keepdim=True)


def scope_predictions(weights, first, inputs, counts):
    joint, logs = observations(weights, inputs)
    base = update(first[0], logs)
    relative = (counts[0] + weights.prior) / ((counts[0].sum() + 1) * weights.prior)
    models, ratio = policies(base, relative)
    modes = forecasts(joint, torch.stack(list(models.values())))
    return dict(zip(models, modes, strict=True)), ratio, logs


def restoration(first, logs, joint):
    # Retract a consecutive block of observed instances and restore it by ID.
    records = dict(enumerate(logs))
    removed = {i: records.pop(i) for i in range(8, 24)}

    def replay():
        values = torch.stack([records.get(i, torch.zeros_like(logs[0])) for i in range(len(logs))])
        return forecasts(joint, update(first, values)[None])[0, :, 1::2].sum(-1)

    original = forecasts(joint, update(first, logs)[None])[0, :, 1::2].sum(-1)
    after = replay()
    records.update(removed)
    corrected = replay()
    assert torch.equal(original, corrected) and torch.equal(original[:9], after[:9])
    return int(((after - original).abs() > 1e-10).sum())


def study(weights, cohorts):
    sources = [
        (run, shift.change(index), weights.posterior(history))
        for run, data in cohorts.items()
        for index, (history, _) in enumerate(data)
    ]
    losses, ratios, changed = {}, {}, []
    for scenario, offset in (("missing", 0), ("present", 1)):
        errors = defaultdict(list)
        records = []
        for run, data in cohorts.items():
            for group, (history, rows) in enumerate(data):
                removed = shift.change(group + offset)
                allowed = [p for source, kind, p in sources if source != run and kind != removed]
                assert len(allowed) == 24
                counts = torch.stack(allowed).sum(0)
                first = weights.posterior(history[:1])
                inputs = [row[:4] for row in rows]
                predictions, ratio, logs = scope_predictions(weights, first, inputs, counts)
                labels = torch.tensor([row[4] for row in rows])
                if scenario == "missing":
                    changed.append(restoration(first[0], logs, observations(weights, inputs)[0]))
                records.append(ratio)
                for name, modes in predictions.items():
                    errors[name].append((modes[:, 1::2].sum(-1) - labels).square())
        losses[scenario] = {key: torch.stack(rows) for key, rows in errors.items()}
        ratios[scenario] = torch.stack(records)
    return losses, ratios, changed


def summary(losses, ratios, changed):
    groups = {}
    for scenario, table in losses.items():
        trusted = ratios[scenario] >= 2
        links = trusted[:, 1:].int() - trusted[:, :-1].int()
        groups[scenario] = {
            "brier": {k: float(v.mean()) for k, v in table.items()},
            "firstEight": {k: float(v[:, :8].mean()) for k, v in table.items()},
            "later": {k: float(v[:, 8:].mean()) for k, v in table.items()},
            "trustDecisions": int(trusted.sum()),
            "withdraw": int((links == -1).sum()),
            "enter": int((links == 1).sum()),
            "switchingScopes": int(links.any(1).sum()),
        }
    gains = {k: min(float((table["online"] - table[k]).mean()) for table in losses.values()) for k in RULES}
    selected = min(gains, key=lambda k: (-gains[k], k))
    return {
        "run": 692,
        "cases": 3072,
        "scopes": len(changed),
        "results": groups,
        "restoration": {"changedPredictions": sum(changed), "restoredExactly": True},
        "minimumGain": gains,
        "selected": selected,
        "developmentPass": gains[selected] >= 0.002,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    weights = RevisionWeights.load(plan.WEIGHTS)
    cohorts = {run: early.histories(run) for run in early.FILES}
    print_report(summary(*study(weights, cohorts)))
