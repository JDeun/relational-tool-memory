"""Trust experience in the temporary relation while keeping the primary relation distinct."""

from collections import defaultdict

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_experience_trust as trust
import rtm_retained_relation as retain
import rtm_temporary_shift as replay
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_memory import RevisionWeights

SECTIONS = {"all": slice(None), "before": slice(24), "change": slice(24, 40), "return": slice(40, None)}


def trajectories(first, prior, counts, logs):
    labels = ["retained", "learn1", "learn8", "learn32"]
    priors = torch.stack([prior, *((counts + s * prior) / (counts.sum() + s) for s in (1, 8, 32))])
    a = first.expand(len(labels), -1)
    b = first.new_zeros((len(labels), len(first), len(first)))
    back = torch.zeros_like(a)
    rows, evidence = [], []
    for likelihood in logs.exp():
        rows.append(a + back + b.sum(1))
        a = a * likelihood
        b = b * likelihood[None, None, :]
        back = back * likelihood
        mass = (a + back + b.sum(1)).sum(-1)
        evidence.append(mass.log())
        a = a / mass[:, None]
        b = b / mass[:, None, None]
        back = back / mass[:, None] + b.sum(2) / 8
        b = (7 / 8) * b + a[:, :, None] * priors[:, None, :] / 32
        a = (31 / 32) * a
    states = torch.stack(rows, dim=1)
    # Select the model from earlier requests alone. The current request enters the forecast exactly once.
    log_values = torch.stack(evidence).T
    past = torch.cat((torch.zeros_like(log_values[:, :1]), log_values[:, :-1].cumsum(1)), dim=1)
    ratio = (past - past[:1]).exp()
    output = dict(zip(labels, states, strict=True))
    for i, label in enumerate(labels[1:], 1):
        output[label.replace("learn", "gate")] = torch.where((ratio[i] >= 2)[:, None], states[i], states[0])
    return output, ratio


def predict(weights, first, inputs, counts):
    joint, logs = trust.observations(weights, inputs)
    rows, ratio = trajectories(first, weights.prior, counts, logs)
    reference, _ = retain.retained(first, weights.prior, logs, ((32, 8),))
    torch.testing.assert_close(rows["retained"], reference[0], rtol=0, atol=1e-12)
    tracks = replay.tracks(first, weights.prior, logs)
    rows.update({k: tracks[k] for k in ("online", "recall32")})
    modes = trust.forecasts(joint, torch.stack(list(rows.values())))
    return dict(zip(rows, modes, strict=True)), ratio


def summarize(weights, pairs):
    result = {}
    for condition in ("stable", "temporary"):
        losses = defaultdict(list)
        decisions = []
        for groups, counts in pairs:
            for index in range(len(groups)):
                history, rows = replay.replace_section(groups, index, change=condition == "temporary")
                modes, ratio = predict(weights, weights.posterior(history[:1])[0], [item[:4] for item in rows], counts)
                decisions.append(ratio[1:] >= 2)
                truth = torch.tensor([item[4] for item in rows])
                for k, values in modes.items():
                    losses[k].append((values[:, 1::2].sum(-1) - truth).square())
        result[condition] = {
            "accepted": dict(
                zip(("gate1", "gate8", "gate32"), torch.stack(decisions).sum((0, 2)).tolist(), strict=True)
            ),
            "brier": {
                name: {key: float(torch.stack(errors)[:, section].mean()) for key, section in SECTIONS.items()}
                for name, errors in losses.items()
            },
        }
    return result


def study(weights):
    cohorts = {run: early.histories(run) for run in early.FILES}
    counts = {run: sum(weights.posterior(history)[0] for history, _ in cohorts[run]) for run in (669, 677)}
    dev = summarize(weights, [(cohorts[669], counts[677]), (cohorts[677], counts[669])])
    stable = dev["stable"]["brier"]
    eligible = [
        k for k in stable if k.startswith(("learn", "gate")) and stable[k]["all"] <= stable["online"]["all"] + 0.002
    ]
    selected = min(eligible, key=lambda k: (dev["temporary"]["brier"][k]["all"], k)) if eligible else None
    held = summarize(weights, [(cohorts[679], counts[669] + counts[677])])
    temporary = held["temporary"]["brier"]
    control = held["stable"]["brier"]
    passed = bool(
        selected
        and control[selected]["all"] <= control["online"]["all"] + 0.002
        and all(
            temporary[k]["all"] - temporary[selected]["all"] >= 0.002
            and temporary[k]["return"] >= temporary[selected]["return"]
            for k in ("recall32", "retained")
        )
    )
    return {"run": 700, "development": dev, "replay": held, "selected": selected, "replayPass": passed}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print_report(study(RevisionWeights.load(plan.WEIGHTS)))
