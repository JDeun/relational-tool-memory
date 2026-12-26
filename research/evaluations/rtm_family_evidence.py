"""Decide whether old and temporary relations share a family, using non-target witnesses alone."""

import math
from collections import defaultdict

import rtm_duration_recall as dr
import rtm_partial_transfer as transfer
import rtm_timing_factors as factors
import torch

from rtm_model.revision_memory import PARENT


def predict(prior, first, joint, logs):
    kernels = transfer.transitions(prior)
    diff = prior * (PARENT[:, None] != PARENT)
    opposite = 0.9 * diff / diff.sum(-1, keepdim=True) + 0.1 * prior
    matrices = (kernels["partial"], opposite, kernels["independent"], (kernels["partial"] + opposite) / 2)
    predictions, likelihoods = [], []
    for kernel in matrices:
        states, active = dr.duration(first, kernel, logs, 4, 1 / 32, 1 / 4, 0.25, waiting_phases=1)
        masses = torch.bmm(states[:, None], joint).squeeze(1)
        evidence = masses.sum(-1)
        likelihoods.append(evidence.log().cumsum(0))
        predictions.append(torch.stack((masses[:, 1::2].sum(-1) / evidence, active), dim=1))
    related, cross, independent, merged = predictions
    log_ratio = likelihoods[0] - likelihoods[1]
    blend = torch.lerp(cross, related, log_ratio.sigmoid()[:, None])
    torch.testing.assert_close(merged, blend, rtol=0, atol=1e-10)
    choice = (log_ratio >= math.log(2)).long() - (log_ratio <= -math.log(2)).long()
    hard = torch.where((choice > 0)[:, None], related, torch.where((choice < 0)[:, None], cross, independent))
    return {"related": related, "cross": cross, "independent": independent, "blend": blend, "hard": hard}, choice


def evaluate(weights, run):
    predictions = defaultdict(list)
    selections = defaultdict(list)
    for first, joint, logs, labels, active in factors.batches(weights, run):
        candidates, choice = predict(weights.prior, first, joint, logs)
        condition = "change" if active.any() else "stable"
        if active.any():
            candidates["knownDirection"] = candidates["related" if run == 718 else "cross"]
            past = active.long().cumsum(0) > 0
            for section, indices in (("before", ~past), ("during", active), ("return", past & ~active)):
                selections[section].append(choice[indices])
        else:
            selections[condition].append(choice)
        truth = torch.stack([labels.double(), active.double()], dim=1)
        for k, pred in candidates.items():
            predictions[(condition, k)].append((pred - truth).square())
    counts = {}
    for phase, rows in selections.items():
        choice = torch.cat(rows)
        counts[phase] = {
            "related": int((choice == 1).sum()),
            "cross": int((choice == -1).sum()),
            "undecided": int((choice == 0).sum()),
        }
        if phase == "during":
            counts[phase]["wrong"] = counts[phase]["cross" if run == 718 else "related"]
    results = {"change": {}, "stable": {}}
    for (condition, k), rows in predictions.items():
        assert len(rows) == 16
        target, state = torch.cat(rows).mean(0).tolist()
        results[condition][k] = {"target": target, "state": state}
    gains = {}
    for k in ("hard", "blend"):
        gains[k] = {
            f"{env}-{key}": results[env]["independent"][key] - results[env][k][key]
            for env in results
            for key in ("state", "target")
        }
    return {"losses": results, "choice": counts, "gains": gains}


def main():
    torch.set_num_threads(1)
    weights = dr.RevisionWeights.load(dr.plan.WEIGHTS)
    results = {str(run): evaluate(weights, run) for run in (718, 720)}
    passed = {}
    for k in ("hard", "blend"):
        rows = [v["gains"][k] for v in results.values()]
        passed[k] = all(min(v["change-target"], v["change-state"]) > 0 and v["stable-target"] >= -0.0005 for v in rows)
    dr.print_report({"run": 722, "cases": 4096, "primary": "hard", "reports": results, "passes": passed})


if __name__ == "__main__":
    main()
