"""Test paired evidence transfer with one revision type missing from history."""

from collections import defaultdict
from statistics import fmean

import rtm_active_internal_memory as plan
import rtm_early_revision_transfer as early
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_memory import RevisionWeights


def change(index):
    return trial.experiment.PANELS[index % 8].split("/")[1]


def evaluate(weights, cohorts, count):
    sources = [
        (run, change(index), weights.posterior(history))
        for run, data in cohorts.items()
        for index, (history, _) in enumerate(data)
    ]
    raw = {name: defaultdict(list) for name in ("missing", "present")}
    for run, data in cohorts.items():
        for group, (history, rows) in enumerate(data):
            held = {"missing": change(group), "present": change(group + 1)}
            assert len(set(held.values())) == 2
            for split, removed in held.items():
                allowed = [posterior for source, kind, posterior in sources if source != run and kind != removed]
                assert len(allowed) == 24
                for name, post in early.posteriors(weights, history[:count], torch.stack(allowed).sum(0)):
                    errors = []
                    for gate, route, target, states, label, _ in rows:
                        p = float(weights.relations(post, gate, route, target, states)[0, 1::2].sum())
                        errors.append((p - label) ** 2)
                    raw[split][name].append((change(group), fmean(errors)))
    table = {
        split: {name: fmean(value for _, value in records) for name, records in values.items()}
        for split, values in raw.items()
    }
    assert table["missing"]["original"] == table["present"]["original"]
    best = min((n for n in table["missing"] if n != "original"), key=lambda n: (max(t[n] for t in table.values()), n))
    detail = {
        split: {
            name: {
                kind: fmean(value for k, value in records if k == kind)
                for kind in sorted({change(g) for g in range(8)})
            }
            for name, records in values.items()
        }
        for split, values in raw.items()
    }
    return {
        "brier": table,
        "byChange": detail,
        "minimaxTransfer": best,
        "improvesBoth": all(row[best] < row["original"] for row in table.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    weights = RevisionWeights.load(plan.WEIGHTS)
    cohorts = {run: early.histories(run) for run in early.FILES}
    print_report(
        {
            "run": 690,
            "cases": 3072,
            "scopes": 48,
            "sourceScopesPerTest": 24,
            "scores": {str(k): evaluate(weights, cohorts, k) for k in (1, 2, 4)},
        }
    )
