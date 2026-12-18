"""Independently reconstruct later inputs and integrate each exposure interval."""

import json

import numpy as np
import rtm_carry_online_budget_refresh as test

data = test.data


def verify():
    doc = json.loads((data.root / "rtm-autoresearch-3312-refresh.json").read_text())
    d, rows = test.fit.inputs()
    initial, after, _, _ = test.rates(d, rows)
    # Recompute as if all inputs were read at max(next, arrival), keeping
    # the original request time in the first write.
    later = np.maximum(d["nextStep"], d["arrival"])
    rebuilt = test.fit.features(
        test.fit.request.inputs(),
        d["first"],
        d["second"],
        later,
        d["nextStep"],
        d["corrected"],
    )
    rebuilt[..., 0, 7] = rows[..., 0, 7]
    with np.load(test.update.PATH) as z:
        i, t, h, j = z["positions"]
        np.testing.assert_array_equal(
            rebuilt[i + 5, t, h, j].reshape(-1, 16), z["unique"][z["index"]]
        )
        assert (d["nextStep"][i + 5, h] > d["arrival"][i + 5, h]).all()
        assert len(np.unique(z["positions"].T, axis=0)) == len(i) == 3654
    errors = []
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        for t, schedule in enumerate(data.primary.SCHEDULES):
            p = d["first"][i, t]
            delta = d["second"][i, t] - p
            b = 2 * delta * (d["targets"][i, :, None] - p)
            a = delta**2
            w = d["weight"][i, t, 0]
            old = initial[:, r, t]
            scales = [
                np.concatenate((old[:6], old[[0, 0, 6, 7]])),
                np.concatenate((after[:, r, t], old[[0, 6, 6, 7]])),
            ]
            for j, env in enumerate(data.primary.gate.prior.ENVS):
                member = np.arange(256) // 128 == j
                for phase, mask in zip(data.PHASES, d["masks"][i], strict=True):
                    live = member[:, None] & mask
                    value = np.zeros(10)
                    for k, ratio in enumerate(scales):
                        period = np.arange(64) >= d["nextStep"][i, :, None]
                        active = (live & (period == k))[:, None]
                        value += (
                            ratio
                            * w
                            * ((active * b).sum(-1) - ratio * (active * a).sum(-1))
                        ).sum((1, 2))
                    ref = doc["rows"][f"{n}/{env}/{schedule}/{phase}"]
                    errors.extend(abs(value / live.sum() - ref))
    assert len(errors) == 480 and max(errors) < 1e-15
    print("later inputs", len(h), "interval means", len(errors), "max", max(errors))


if __name__ == "__main__":
    verify()
