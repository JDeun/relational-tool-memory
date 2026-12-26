"""R2219. Outcome-aware ceilings. No optimized forecast is used for inference."""

import json
import sys

import numpy as np
import rtm_carry_online_current_direction as trial
import torch

review = trial.previous.review
PHASES = ("all", "returnedRule")


def envelope(q, ends, actual, y):
    assert np.isin(y, [0.0, 1.0]).all()
    persistent = (q - y) ** 2
    full = (ends - y) ** 2
    restricted = np.minimum(persistent, full)
    free = np.minimum(restricted[-1], restricted[-2])
    realized = (actual - y) ** 2
    assert (free <= restricted + 1e-13).all()
    assert (restricted[: len(actual)] <= realized + 1e-13).all()
    return persistent, full, restricted, free, realized


def aggregate(x):
    return np.einsum("...hpt,p->...ht", x, review.select.WEIGHT).reshape(
        *x.shape[:-3], 3, 128, 64
    )


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        source = str(f["source"])
        check = trial.prepare(source)
        assert set(check) == set(f.files)
        for k, v in check.items():
            np.testing.assert_array_equal(f[k], v)
        sign, ends = f["sign"], f["endpoint"]
    with np.load(trial.base.PATH) as g, np.load(trial.previous.trial.PATH) as h:
        q = g["forecast"][4]
        np.testing.assert_array_equal(q, h["forecast"][4])
        actual = np.concatenate((g["forecast"][:3], h["forecast"][:3]))
    ref, masks = review.previous.risks(actual)
    _, _, _, y, _, _ = review.previous.score.prior.prev.source.direct.load()
    persistent, full, fixed, free, realized = map(
        aggregate, envelope(q, ends, actual, y.reshape(384, 1, 64))
    )
    np.testing.assert_allclose(ref, realized, rtol=0, atol=1e-14)
    draws = review.paired.draws()
    rows = {}
    primary = {}
    for phase in PHASES:
        mask = masks[phase]

        def mean(x, mask=mask):
            return float(x[mask].mean())

        ceiling = mean(persistent - free)
        assert ceiling > 0
        values = {}
        for i, k in enumerate(trial.NAMES):
            gain = mean(persistent - fixed[i])
            v = {
                "fixedGain": gain,
                "retained": gain / ceiling,
                "directionGap": mean(fixed[i] - free),
                "endGain": mean(persistent - full[i]),
            }
            if i < len(realized):
                v["magnitudeGap"] = mean(realized[i] - fixed[i])
                v["actualGain"] = mean(persistent - realized[i])
                assert (
                    abs(
                        ceiling
                        - v["actualGain"]
                        - v["directionGap"]
                        - v["magnitudeGap"]
                    )
                    < 1e-13
                )
            values[k] = v
        rows[phase] = {"unrestrictedGain": ceiling, "values": values}
        primary[phase] = {
            trial.NAMES[i]: review.paired.estimate(fixed[i] - fixed[3], draws, mask)
            for i in (4, 5)
        }
    return {
        "run": 2219,
        "source": lock,
        "aligned": source,
        "draws": len(draws),
        "rows": rows,
        "zeroCounts": [int((v == 0).sum()) for v in sign],
        "primary": primary,
        "supported": all(
            r["bounds"][0] > 0 for row in primary.values() for r in row.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
