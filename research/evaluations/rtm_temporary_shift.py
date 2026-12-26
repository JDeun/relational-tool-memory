"""Replay an unannounced temporary change with the previous policy returning."""

from collections import defaultdict

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_experience_trust as trust
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_memory import RevisionWeights


def tracks(first, prior, logs):
    result = {"online": trust.update(first, logs)}
    prefix = torch.cat((torch.zeros_like(logs[:1]), logs[:-1].cumsum(0)))
    for window in (4, 8, 16):
        start = (torch.arange(len(logs)) - window).clamp_min(0)
        result[f"last{window}"] = (first.log() + prefix - prefix[start]).softmax(-1)
    for label, anchor in (("reset", prior), ("recall", (prior + first) / 2)):
        for denominator in (16, 32, 64):
            states = [first]
            for observed in logs[:-1]:
                revised = (states[-1].log() + observed).softmax(-1)
                states.append(revised + (anchor - revised) / denominator)
            result[f"{label}{denominator}"] = torch.stack(states)
    return result


def predict(weights, history, inputs):
    joint, logs = trust.observations(weights, inputs)
    first = weights.posterior(history[:1])[0]
    states = tracks(first, weights.prior, logs)
    modes = trust.forecasts(joint, torch.stack(list(states.values())))
    return dict(zip(states, modes, strict=True))


def replace_section(groups, index, *, change):
    history, rows = groups[index]
    source = index // 4 * 4 + (index + 1) % 4 if change else index
    return history, rows[:24] + groups[source][1][24:40] + rows[40:]


def report(weights, cohorts):
    output = {}
    for condition in ("stable", "temporary"):
        losses = defaultdict(list)
        for groups in cohorts:
            for index in range(len(groups)):
                history, rows = replace_section(groups, index, change=condition == "temporary")
                predictions = predict(weights, history, [r[:4] for r in rows])
                labels = torch.tensor([r[4] for r in rows])
                for name, modes in predictions.items():
                    losses[name].append((modes[:, 1::2].sum(-1) - labels).square())
        sections = {"all": slice(None), "start": slice(24), "change": slice(24, 40), "return": slice(40, None)}
        output[condition] = {
            name: {k: float(torch.stack(values)[:, region].mean()) for k, region in sections.items()}
            for name, values in losses.items()
        }
    return output


def gaps(output, key):
    return {
        condition: {segment: online - metrics[key][segment] for segment, online in metrics["online"].items()}
        for condition, metrics in output.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    weights = RevisionWeights.load(plan.WEIGHTS)
    dev = report(weights, [early.histories(r) for r in (669, 677)])
    eligible = [k for k in dev["stable"] if k != "online" and gaps(dev, k)["stable"]["all"] >= -0.002]
    selected = min(eligible, key=lambda k: (dev["temporary"][k]["all"], k)) if eligible else None
    test = report(weights, [early.histories(679)])
    gains = gaps(test, selected) if selected else None
    passed = bool(
        gains
        and gains["stable"]["all"] >= -0.002
        and gains["temporary"]["all"] >= 0.002
        and min(gains["temporary"][k] for k in ("change", "return")) >= 0
    )
    print_report(
        {
            "run": 694,
            "development": dev,
            "selected": selected,
            "replay": test,
            "gains": gains,
            "replayPass": passed,
            "uniqueDevelopmentCases": 2048,
            "uniqueReplayCases": 1024,
        }
    )
