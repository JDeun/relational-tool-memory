"""R2290–2291. Compare deadline-trained policies with frozen timing controls."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_deadline_fit as fit
import rtm_carry_online_current_matched_alarm as matched
import torch

dev = matched.dev
trial = matched.trial
model = fit.fit.model
MATCHED = "ab5ccd7828b4845c914177e993c731203c140f5c2c37235ae3dfb60ba81b3bf0"
REFERENCE = fit.PATH.with_name("rtm-autoresearch-2287-matched-alarms.json")


def forecasts(replay, lock):
    steps, flips, old = dev.policies(replay)
    selected, logits = fit.anchor.run.validate(lock, **fit.OPTIONS)
    fit.anchor.select.validate_policy(selected, logits, flips, fit.fit.NAMES)
    np.testing.assert_array_equal(selected[-1], old["relationOff"])
    with np.load(fit.WEIGHTS) as w:
        assert str(w["source"]) == fit.SOURCE
    alarms = dict(zip(fit.fit.NAMES, selected, strict=True))
    alarms.update(previous=old["internal"], ordinal=old["table_ordinal"])
    pred, choices, audit = dev.select_all(replay[1], steps, flips, alarms)
    assert model.sha(REFERENCE) == MATCHED
    prior = json.loads(REFERENCE.read_text())
    train, test = matched.logits()
    target = matched.rates(matched.stops(train["internal"], [[0, 1]] * 3))
    rules = matched.fit(train["direct"], target)
    assert rules == prior["rules"]["direct"]
    p = matched.stops(test["direct"], rules)
    np.testing.assert_allclose(
        matched.rates(p), prior["gains"]["direct"]["rates"], atol=1e-12, rtol=0
    )
    return pred, choices, audit, p, prior


def gates(rows, protection):
    return {
        "superior": min(
            row[k]["bounds"][0] for row in rows.values() for k in dev.PHASES
        )
        > 0,
        "different": rows["relationOff"]["changed"] >= 0.01,
        "protected": min(min(r["panelMeans"]) for r in protection.values()) >= 0,
    }


def report(replay, lock):
    pred, choices, audit, p, prior = forecasts(replay, lock)
    review = trial.review
    none = replay[0]
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    losses = (replay[1][1:5] - y) ** 2
    risks, masks = review.previous.risks(np.stack([*pred.values(), none]))
    scores = dict(zip([*pred, "none"], risks, strict=True))
    scores["matchedDirect"] = matched.risk_of_randomized_stop(p, losses)
    for phase in dev.PHASES:
        d = (scores["matchedDirect"] - scores["previous"])[masks[phase]].mean()
        assert abs(prior["gains"]["direct"][phase]["mean"] - d) < 1e-13
    draws = review.paired.draws()
    rows = {}
    j = choices["internal"]
    for k, risk in scores.items():
        if k in ("none", "internal"):
            continue
        row = {
            key: trial.compare(risk - scores["internal"], masks[key], draws)
            for key in dev.PHASES
        }
        if k == "matchedDirect":
            diff = 1 - np.take_along_axis(p, j[..., None], axis=-1)[..., 0]
        else:
            diff = choices[k] != j
        row["changed"] = float((diff @ dev.W).mean())
        rows[k] = row
    guard = {
        k: trial.compare(scores["none"] - scores["internal"], masks[k], draws)
        for k in dev.PROTECTED
    }
    checks = gates(rows, guard)
    return {
        "run": 2291,
        "source": lock,
        "weights": model.sha(fit.WEIGHTS),
        "matched": MATCHED,
        "audit": audit,
        "draws": len(draws),
        "brier": {n: float(v.mean()) for n, v in scores.items()},
        "gains": rows,
        "protected": guard,
        "checks": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
