"""A causal phase-type filter for switching away from an old relation and returning."""

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import rtm_active_internal_memory as plan
import rtm_adaptive_recall as adaptive
import rtm_experience_trust as trust
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import rtm_retained_relation as retain
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights


def stream(first, prior, phases=4, enter=1 / 6, leave=1 / 4, chance=0.5, *, waiting_phases=None):
    """Yield the next prior and previous state probability, then consume one likelihood."""
    assert 0 <= chance <= 1 and 0 < enter <= 1 and 0 < leave <= 1
    fixed = (1 - chance) * first
    waiting = first.new_zeros(phases if waiting_phases is None else waiting_phases, len(first))
    waiting[0] = chance * first
    active = first.new_zeros(phases, len(first), len(prior))
    probability = None
    while True:
        evidence = yield fixed + waiting.sum(0) + active.sum((0, 1)), probability
        fixed = fixed * evidence
        waiting = waiting * evidence
        active = active * evidence
        z = fixed.sum() + waiting.sum() + active.sum()
        probability = active.sum() / z
        # Return to A without multiplying A's likelihood by the observations of B.
        fixed = (fixed + leave * active[-1].sum(-1)) / z
        arriving = enter * waiting[-1, :, None] * prior
        active = ((1 - leave) * active + torch.cat([arriving[None], leave * active[:-1]])) / z
        waiting = ((1 - enter) * waiting + torch.cat([torch.zeros_like(waiting[:1]), enter * waiting[:-1]])) / z


def duration(first, prior, logs, phases=4, enter=1 / 6, leave=1 / 4, chance=0.5, *, waiting_phases=None):
    """Return priors before each witness and probability of a change after it."""
    forward = stream(first, prior, phases, enter, leave, chance, waiting_phases=waiting_phases)
    forecasts, probabilities = [], []
    state, _ = next(forward)
    for evidence in logs.exp():
        forecasts.append(state)
        state, probability = forward.send(evidence)
        probabilities.append(probability)
    priors = torch.stack(forecasts)
    torch.testing.assert_close(priors.sum(-1), torch.ones_like(priors[:, 0]), rtol=0, atol=1e-12)
    return priors, torch.stack(probabilities)


def predict(weights, history, inputs, chance=0.5):
    joint, logs = trust.observations(weights, inputs)
    first = weights.posterior(history[:1])[0]
    priors, probability = duration(first, weights.prior, logs, chance=chance)
    return trust.forecasts(joint, priors[None])[0], probability


def replay(weights, run, name, chance):
    import rtm_current_relation as current

    archive = fresh.read(Path(f"research/results/rtm-autoresearch-{name}-evidence.json.gz"))
    assert digest(archive["sealed"]) == archive["seal"]
    result = {key: [] for key in ("adaptive", "duration")}
    errors = {key: [] for key in result}
    for test in (run, run + 1):
        trial.select_fixture(test)
        scopes = archive["sealed"]["data"]["groups"][str(test)]
        entries = list(one.verified_inputs(scopes, weights))
        for i, scope in enumerate(scopes):
            rows = entries[64 * i : 64 * (i + 1)]
            history = rows[0][2]
            inputs = [row[-1] for row in rows]
            modes, prob = predict(weights, history, inputs, chance)
            old, ratio = adaptive.predict(weights, history, inputs)
            _, changed = retain.predict(weights, history, inputs, ((32, 8),))
            sections = np.full(64, 3)
            if test == run:
                start, stop, _ = trial.excursion(trial.domain(scope["split"]), scope["group"])
                sections[:start], sections[start:stop], sections[stop:] = 0, 1, 2
            meta = scope["meta"]
            labels = torch.tensor(
                [
                    trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"])
                    for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True)
                ]
            )
            for k, p, score in (
                ("adaptive", ratio.sigmoid() * changed[0], old["mix1"]),
                ("duration", prob, modes[:, 1::2].sum(-1)),
            ):
                result[k].append((sections, p.numpy()))
                errors[k].append((score - labels).square())
    report = {}
    for key, observations in result.items():
        summary = current.score(observations)
        error = torch.stack(errors[key])
        report[key] = {
            "state": summary["stateBrier"],
            "detection": summary["primary"],
            "target": float(error[:16].mean()),
            "stable": float(error[16:].mean()),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cautious", action="store_true")
    cautious = parser.parse_args().cautious
    torch.set_num_threads(1)
    weights = RevisionWeights.load(plan.WEIGHTS)
    rows = {
        str(run): replay(weights, run, name, 0.25 if cautious else 0.5)
        for run, name in ((696, "696-excursion"), (701, "701-decoder"), (705, "705-decoder"))
    }
    gains = {
        k: fmean(v["adaptive"][k] - v["duration"][k] for v in rows.values()) for k in ("state", "target", "stable")
    }
    print_report(
        {
            "run": 710 if cautious else 709,
            "cases": 6144,
            "comparisons": rows,
            "gains": gains,
            "replayPass": gains["state"] > 0 and gains["target"] >= 0 and gains["stable"] >= -0.0005,
        }
    )


if __name__ == "__main__":
    main()
