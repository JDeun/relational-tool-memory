"""Evaluate the posterior that the old relation is temporarily inactive."""

import argparse
from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_adaptive_recall as adaptive
import rtm_decoder_trial as decoder
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import rtm_retained_relation as retain
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights


def state_probabilities(archive, weights):
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    decoder.verify(sealed, weights, decoder.ADAPTIVE)
    data = sealed["data"]
    by_scope = []
    for index, run in enumerate(decoder.ADAPTIVE):
        trial.select_fixture(run)
        scopes = data["groups"][str(run)]
        rows = list(one.verified_inputs(scopes, weights))
        for ordinal, scope in enumerate(scopes):
            batch = rows[ordinal * 64 : (ordinal + 1) * 64]
            history = batch[0][2]
            inputs = [r[-1] for r in batch]
            _, ratio = adaptive.predict(weights, history, inputs)
            _, temporary = retain.predict(weights, history, inputs, ((32, 8),))
            begin = index * 1024 + ordinal * 64
            reference = [row["changeProbability"] for row in data["cases"][begin : begin + 64]]
            np.testing.assert_allclose(temporary[0].numpy(), reference, atol=1e-12, rtol=0)
            probability = (ratio.sigmoid() * temporary[0]).numpy()
            sections = np.full(64, 3)
            if run == 705:
                start, stop, _ = trial.excursion(trial.domain(scope["split"]), scope["group"])
                sections[:start], sections[start:stop], sections[stop:] = 0, 1, 2
            by_scope.append((sections, probability))
    return by_scope


def times(values):
    return {
        "count": len(values),
        "medianSteps": float(np.median(values)) if values else None,
        "meanSteps": float(np.mean(values)) if values else None,
    }


def metrics(scopes, threshold):
    hits, resets = [], []
    alarms = 0
    for sections, probability in scopes:
        active = probability >= threshold
        if (sections == 3).all():
            alarms += int(active.any())
            continue
        detected = np.flatnonzero(active[sections == 1])
        if len(detected):
            hits.append(int(detected[0]))
            recovery = np.flatnonzero(~active[sections == 2])
            if len(recovery):
                resets.append(int(recovery[0]))
    phases, values = (np.concatenate(x) for x in zip(*scopes, strict=True))
    alert = values >= threshold
    return {
        "threshold": threshold,
        "detected": times(hits),
        "firstBelowAfterReturnAmongDetected": times(resets),
        "stableScopesWithAnyAlarm": alarms,
        "stableFalseAlarms": int(alert[phases == 3].sum()),
        "activeStepsDetected": int(alert[phases == 1].sum()),
        "stepsFlagged": int(alert.sum()),
        "precision": float(np.mean(phases[alert] == 1)) if alert.any() else None,
        "recall": float(np.mean(alert[phases == 1])),
    }


def score(scopes):
    assert len(scopes) == 32
    phases, values = (np.concatenate(x) for x in zip(*scopes, strict=True))
    active = phases == 1
    return {
        "run": 707,
        "steps": len(phases),
        "temporaryScopes": 16,
        "stableScopes": 16,
        "stateBrier": float(np.mean((values - active) ** 2)),
        "allStableBrier": float(active.mean()),
        "phase": {
            name: {"count": int((phases == i).sum()), "mean": float(np.mean(values[phases == i]))}
            for i, name in enumerate(("before", "temporary", "return", "stable"))
        },
        "primary": metrics(scopes, 0.5),
        "sensitivity": [metrics(scopes, t) for t in (0.1, 0.25)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print_report(score(state_probabilities(fresh.read(args.data), RevisionWeights.load(plan.WEIGHTS))))
