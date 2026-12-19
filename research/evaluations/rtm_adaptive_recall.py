"""Select a stable or transient policy model from observed witnesses, before any target."""

from collections import defaultdict
from pathlib import Path

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_experience_trust as trust
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import rtm_retained_relation as retain
import rtm_temporary_shift as drift
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

ODDS = (1 / 16, 1 / 4, 1, 4)


def predict(weights, history, inputs):
    joint, logs = trust.observations(weights, inputs)
    first = weights.posterior(history[:1])[0]
    stationary = trust.update(first, logs)
    temporary, _ = retain.retained(first, weights.prior, logs, ((32, 8),))
    priors = torch.cat((stationary[None], temporary))
    masses = torch.bmm(priors.transpose(0, 1), joint).transpose(0, 1)
    evidence = masses.sum(-1)
    log_ratio = (evidence[1].log() - evidence[0].log()).cumsum(0)
    conditional = masses[:, :, 1::2].sum(-1) / evidence
    base, alternative = conditional
    outputs = {"online": base, "retained": alternative}
    for odds in ODDS:
        weight = (log_ratio + log_ratio.new_tensor(odds).log()).sigmoid()
        outputs[f"mix{odds}"] = torch.lerp(base, alternative, weight)
        outputs[f"hard{odds}"] = torch.where(weight >= 0.5, alternative, base)
        outputs[f"fixed{odds}"] = torch.lerp(base, alternative, odds / (1 + odds))
        # Equivalence to mixing unnormalized predictive mass with previous odds.
        previous = torch.cat((log_ratio.new_zeros(1), log_ratio[:-1]))
        combined = masses[0] + odds * previous.exp()[:, None] * masses[1]
        torch.testing.assert_close(
            outputs[f"mix{odds}"], combined[:, 1::2].sum(-1) / combined.sum(-1), rtol=0, atol=1e-12
        )
    return outputs, log_ratio


def loss_table(weights, batches):
    errors = defaultdict(list)
    for history, inputs, truth in batches:
        candidates, _ = predict(weights, history, inputs)
        labels = torch.tensor(truth)
        for key, forecast in candidates.items():
            errors[key].append((labels - forecast).square())
    return {key: float(torch.stack(values).mean()) for key, values in errors.items()}


def development(cohorts, change):
    for groups in cohorts:
        for i in range(len(groups)):
            history, rows = drift.replace_section(groups, i, change=change)
            yield history, [r[:4] for r in rows], [r[4] for r in rows]


def batches(weights, run):
    name = "696-excursion" if run in (696, 697) else "701-decoder"
    path = Path(f"research/results/rtm-autoresearch-{name}-evidence.json.gz")
    archive = fresh.read(path)
    assert digest(archive["sealed"]) == archive["seal"]
    trial.select_fixture(run)
    scopes = archive["sealed"]["data"]["groups"][str(run)]
    entries = list(one.verified_inputs(scopes, weights))
    for i, scope in enumerate(scopes):
        batch = entries[64 * i : 64 * (i + 1)]
        packets = archive["outcomes"][scope["meta"]["name"]]
        labels = [
            trial.verified_outcome(scope["meta"], row, packet, archive["seal"], scope["split"])
            for row, packet in zip(scope["rows"], packets, strict=True)
        ]
        yield batch[0][2], [r[-1] for r in batch], labels


def report(weights):
    cohorts = [early.histories(run) for run in (669, 677)]
    stationary = loss_table(weights, development(cohorts, False))
    changed = loss_table(weights, development(cohorts, True))
    eligible = [
        k for k in stationary if k.startswith(("mix", "hard")) and stationary[k] - stationary["online"] <= 0.0005
    ]
    selected = min(eligible, key=lambda k: (stationary[k] + changed[k], k)) if eligible else None
    replay = {str(run): loss_table(weights, batches(weights, run)) for run in (696, 697, 701, 702)}
    cost = (
        {key: row[selected] - row["retained" if key in ("696", "701") else "online"] for key, row in replay.items()}
        if selected
        else {}
    )
    return {
        "run": 704,
        "selected": selected,
        "cost": cost,
        "passesReplay": bool(cost and max(cost.values()) <= 0.0005),
        "development": {"stable": stationary, "temporary": changed},
        "replay": replay,
        "replayCases": 4096,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print_report(report(RevisionWeights.load(plan.WEIGHTS)))
