"""Use calibration marginal likelihood to gate a revision prior under shift."""

from collections import defaultdict
from statistics import fmean

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_revision_prior_shift as shift
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_memory import RevisionWeights


def candidates(weights, history, counts):
    base = weights.posterior(history)
    transfer_prior = (counts + weights.prior) / (counts.sum(-1, keepdim=True) + 1)
    unscaled = base * transfer_prior / weights.prior
    ratio = unscaled.sum(-1, keepdim=True)
    transferred = unscaled / ratio
    torch.testing.assert_close(transferred, dict(early.posteriors(weights, history, counts))["transfer1"])
    yield "original", base
    yield "transfer1", transferred
    for threshold in (1, 2, 4, 8):
        yield f"hard{threshold}", torch.where(ratio >= threshold, transferred, base)
    for denominator in (1, 4, 16):
        yield f"mix1over{denominator}", (denominator * base + unscaled) / (denominator + ratio)


def evaluate(weights, cohorts, count):
    sources = [
        (run, shift.change(index), weights.posterior(history))
        for run, data in cohorts.items()
        for index, (history, _) in enumerate(data)
    ]
    raw = {name: defaultdict(list) for name in ("missing", "present")}
    for run, data in cohorts.items():
        for group, (history, rows) in enumerate(data):
            for split, omitted in (("missing", group), ("present", group + 1)):
                allowed = [p for source, kind, p in sources if source != run and kind != shift.change(omitted)]
                assert len(allowed) == 24
                reuse = {}
                for name, post in candidates(weights, history[:count], torch.stack(allowed).sum(0)):
                    torch.testing.assert_close(post.sum(-1), torch.ones_like(post[:, 0]))
                    key = tuple(post[0].tolist())
                    if key not in reuse:
                        errors = []
                        for gate, route, target, states, label, _ in rows:
                            p = float(weights.relations(post, gate, route, target, states)[0, 1::2].sum())
                            errors.append((p - label) ** 2)
                        reuse[key] = fmean(errors)
                    raw[split][name].append(reuse[key])
    table = {split: {arm: fmean(values) for arm, values in row.items()} for split, row in raw.items()}
    worst = {arm: min(row["original"] - row[arm] for row in table.values()) for arm in table["missing"]}
    return {"brier": table, "minimumGains": worst}


if __name__ == "__main__":
    torch.set_num_threads(4)
    weights = RevisionWeights.load(plan.WEIGHTS)
    cohorts = {run: early.histories(run) for run in early.FILES}
    scores = {str(count): evaluate(weights, cohorts, count) for count in (1, 2, 4)}
    gains = scores["1"]["minimumGains"]
    best = min((name for name in gains if name.startswith(("hard", "mix"))), key=lambda name: (-gains[name], name))
    print_report(
        {"run": 691, "scores": scores, "cases": 3072, "selected": best, "passesDevelopment": gains[best] >= 0.002}
    )
