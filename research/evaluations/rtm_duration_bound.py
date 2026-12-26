"""Post-hoc timing control and conditional Brier floor with the true relation class."""

from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_experience_trust as trust
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout import print_report
from rtm_internal_readout_oracle import oracle_probability

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights


def known_state(weights, history, inputs, phases):
    joint, logs = trust.observations(weights, inputs)
    first = weights.posterior(history[:1])[0]
    active = torch.tensor(phases, dtype=torch.bool)
    same = trust.update(first, logs * (~active)[:, None])
    other = trust.update(weights.prior, logs * active[:, None])
    states = torch.where(active[:, None], other, same)
    masses = trust.forecasts(joint, states[None])
    return masses[0, :, 1::2].sum(-1).numpy()


def evaluate(run, archive, weights):
    trial.select_fixture(run)
    data = archive["sealed"]["data"]
    offset = (run % 2 == 0) * 1024
    cases = data["cases"][offset : offset + 1024]
    scopes = data["groups"][str(run)]
    rows = list(one.verified_inputs(scopes, weights))
    known, oracle, phases = [], [], []
    for i, scope in enumerate(scopes):
        group = scope["group"]
        start, end, alternate = trial.excursion(trial.domain(scope["split"]), group)
        batch = rows[i * 64 : i * 64 + 64]
        inputs = [row[-1] for row in batch]
        active = [run % 2 == 1 and start <= t < end for t in range(64)]
        phases.extend(active)
        known.extend(known_state(weights, batch[0][2], inputs, active))
        for flag, (gate, route, target, states), row in zip(active, inputs, scope["rows"], strict=True):
            oracle.append(
                oracle_probability(gate, route, target, states[route], alternate if flag else group, row["episode"])
            )
    q = np.asarray(oracle)
    forecasts = {k: np.array([case["direct"][k] for case in cases]) for k in ("online", "adaptive", "duration")}
    forecasts["timing"] = np.asarray(known)
    forecasts["internal"] = np.array(archive["sealed"]["proof"]["on"][offset : offset + 1024])
    if not any(phases):
        np.testing.assert_allclose(forecasts["timing"], forecasts["online"], atol=1e-12, rtol=0)
    result = {}
    for key, mask in (
        ("all", np.ones(1024, dtype=bool)),
        ("active", np.array(phases)),
        ("unchanged", ~np.array(phases)),
    ):
        if not mask.any() or (key == "unchanged" and mask.all()):
            continue
        gaps = {k: float(np.mean((q[mask] - p[mask]) ** 2)) for k, p in forecasts.items()}
        result[key] = {
            "cases": int(mask.sum()),
            "floor": float((q[mask] * (1 - q[mask])).mean()),
            "excess": gaps,
            "timingGain": gaps["duration"] - gaps["timing"],
            "internalGain": gaps["duration"] - gaps["internal"],
        }
    return result


def main():
    torch.set_num_threads(1)
    weights = RevisionWeights.load(plan.WEIGHTS)
    results = {}
    for first in (711, 713):
        archive = fresh.read(Path(f"research/results/rtm-autoresearch-{first}-decoder-evidence.json.gz"))
        assert digest(archive["sealed"]) == archive["seal"]
        for run in (first, first + 1):
            results[str(run)] = evaluate(run, archive, weights)
    print_report(
        {
            "run": 715,
            "reports": results,
            "timingPriority": all(results[k]["all"]["timingGain"] >= 0.002 for k in ("711", "713")),
        }
    )


if __name__ == "__main__":
    main()
