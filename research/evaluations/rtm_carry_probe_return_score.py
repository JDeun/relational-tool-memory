"""R1868. Compare return-aware trust with full retention and elapsed time."""

import json
import sys

import numpy as np
import rtm_carry_probe_return as trial
import torch

study = trial.study
prev = study.prev


def load(lock):
    sha = prev.b.decoder.sha256_file
    assert sha(trial.PATH) == lock and sha(study.fork.PATH) == trial.LOCK
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(study.fork.PATH, allow_pickle=False) as old,
    ):
        assert tuple(f["names"]) == trial.NAMES and str(f["source"]) == trial.LOCK
        np.testing.assert_array_equal(f["steps"], old["steps"])
        _, lag = study.windows(f["steps"])
        p, rates = f["p"], f["rates"]
        assert p.shape == rates.shape == (6, 384, 64)
        assert (
            0 <= rates.min() <= rates.max() <= 1 + 1e-12
            and 0 <= p.min() <= p.max() <= 1
        )
        assert not rates[:, lag <= 0].any()
        np.testing.assert_array_equal(rates[-1], lag > 0)
        np.testing.assert_array_equal(rates[1] + rates[2], rates[3])
        full, blank = old["law"][[0, -1], ..., 1].sum(-1)
        np.testing.assert_array_equal(p, full + rates * (blank - full))
        np.testing.assert_array_equal(p[0], full)
        return (
            p.reshape(6, 3, 128, 64),
            rates.reshape(6, 3, 128, 64),
            lag.reshape(3, 128, 64),
        )


def report(lock):
    p, rates, lag = load(lock)
    _, _, matched, y, phase, novel = prev.direct.load()
    later = lag > 0
    assert later.sum() == 15746
    groups = {
        "later": later,
        "novel": later & novel[..., None],
        "unmatched": later & ~matched[..., None],
        "early": later & (lag <= 4),
        "middle": (lag > 4) & (lag <= 16),
        "late": lag > 16,
    }
    for i, k in enumerate(("stable", "change", "fault", "ruleReturn", "faultReturn")):
        groups[k] = later & matched[..., None] & (phase == i)
    risk = (p - y) ** 2
    draws = prev.paired.draws()
    rows = {}
    for j, name in enumerate(trial.NAMES):
        delta = risk[0] - risk[j]

        def pair(d):
            return {k: prev.paired.estimate(d, draws, v) for k, v in groups.items()}

        rows[name] = {
            "gain": pair(delta),
            "primaryVsThis": pair(risk[j] - risk[1]),
            "discount": {k: float(rates[j][v].mean()) for k, v in groups.items()},
            "laterBrier": float(risk[j][later].mean()),
            "panels": (
                np.where(later, delta, 0).sum((1, 2)) / later.sum((1, 2))
            ).tolist(),
        }
    main = rows["changeEnded"]
    test = main["gain"]
    passed = (
        min(main["panels"]) >= 0.0005
        and test["later"]["bounds"][0] > 0
        and all(
            test[k]["mean"] >= 0
            for k in ("change", "fault", "ruleReturn", "faultReturn", "novel")
        )
        and all(
            v["primaryVsThis"]["later"]["mean"] > 0
            for k, v in rows.items()
            if k != "changeEnded"
        )
    )
    rr = test["ruleReturn"]["mean"]
    return {
        "run": 1868,
        "newTargets": 0,
        "development": True,
        "source": lock,
        "results": rows,
        "pass": bool(passed),
        "predictionMet": bool(
            rr > 0 and rr > rows["faultEnded"]["gain"]["ruleReturn"]["mean"]
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
