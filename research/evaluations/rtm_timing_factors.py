"""Factor the assumed change prevalence, waiting time and time to recover."""

from pathlib import Path
from statistics import fmean

import rtm_duration_recall as dr
import torch

from rtm_model.revision_evidence import digest

TRIALS = (696, 701, 705, 711, 713)
POLICIES = {
    "original": (1, 1, 0.5),
    "oneOne": (1, 1, 0.25),
    "fourOne": (4, 1, 0.25),
    "oneFour": (1, 4, 0.25),
    "fourFour": (4, 4, 0.25),
}


def batches(weights, first):
    name = "excursion" if first == 696 else "decoder"
    path = Path(f"research/results/rtm-autoresearch-{first}-{name}-evidence.json.gz")
    archive = dr.fresh.read(path)
    assert digest(archive["sealed"]) == archive["seal"]
    for test in (first, first + 1):
        dr.trial.select_fixture(test)
        scopes = archive["sealed"]["data"]["groups"][str(test)]
        entries = list(dr.one.verified_inputs(scopes, weights))
        for i, scope in enumerate(scopes):
            rows = entries[64 * i : 64 * i + 64]
            inputs = [row[-1] for row in rows]
            history = rows[0][2]
            joint, logs = dr.trust.observations(weights, inputs)
            prior = weights.posterior(history[:1])[0]
            meta = scope["meta"]
            labels = torch.tensor(
                [
                    dr.trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"])
                    for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True)
                ]
            )
            active = torch.zeros(64, dtype=torch.bool)
            if test == first:
                start, end, _ = dr.trial.excursion(dr.trial.domain(scope["split"]), scope["group"])
                active[start:end] = True
            yield prior, joint, logs, labels, active


def policies(prior, first, logs):
    for k, (wait, stay, chance) in POLICIES.items():
        yield (
            k,
            dr.duration(
                first,
                prior,
                logs,
                stay,
                1 / 32 if wait == 1 else 1 / 6,
                1 / 8 if stay == 1 else 1 / 4,
                chance,
                waiting_phases=wait,
            ),
        )


def evaluate(weights, trial, variants=policies):
    predictions = {}
    for first, joint, logs, labels, active in batches(weights, trial):
        for name, (states, prob) in variants(weights.prior, first, logs):
            modes = dr.trust.forecasts(joint, states[None])[0]
            pred = modes[:, 1::2].sum(-1)
            predictions.setdefault(name, []).append(
                torch.stack(((pred - labels) ** 2, (prob - active.double()) ** 2, active.double(), prob))
            )
    results = {}
    for key, rows in predictions.items():
        err, state, active, prob = torch.stack(rows).transpose(0, 1)
        assert err.shape == (32, 64) and not active[16:].any()
        results[key] = {
            "state": float(state.mean()),
            "change": float(err[:16].mean()),
            "stable": float(err[16:].mean()),
            "during": float(err[active.bool()].mean()),
            "alarms": int((prob[16:] >= 0.5).sum()),
            "detected": int(((prob >= 0.5) & active.bool()).any(1).sum()),
        }
    return results


def aggregate(rows, candidate, reference):
    gains = {}
    for condition, group in (("original", TRIALS[:-1]), ("shifted", TRIALS[-1:])):
        gains[condition] = {
            key: fmean(rows[str(run)][reference][key] - rows[str(run)][candidate][key] for run in group)
            for key in ("state", "change", "stable", "during")
        }
    return {
        "gains": gains,
        "pass": all(v["state"] > 0 and v["change"] >= 0 and v["stable"] >= -0.0005 for v in gains.values()),
    }


def main():
    torch.set_num_threads(1)
    weights = dr.RevisionWeights.load(dr.plan.WEIGHTS)
    rows = {str(run): evaluate(weights, run) for run in TRIALS}
    dr.print_report(
        {
            "run": 716,
            "cases": 10240,
            "primary": "oneFour",
            "results": rows,
            "comparisons": {key: aggregate(rows, key, "original") for key in POLICIES if key != "original"},
        }
    )


if __name__ == "__main__":
    main()
