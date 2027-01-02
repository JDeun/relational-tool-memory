"""R1885. Attribute changes separately to the reader and the fitted matrices."""

import json
import sys

import numpy as np
import rtm_carry_probe_temporal_cross as study
import rtm_carry_probe_temporal_score as score
import torch

REF = "2fda09408be028a98e51859d097981e993a913582bfaee0c12a8bc773293fc02"


def mix(v):
    return 0.9 * v[:, 0] + 0.1 * v[:, 1]


def distribute(a, b, c, d):
    # Positive is a reduction from the all-derivative baseline d to internal a.
    reader = 0.5 * ((b - a) + (d - c))
    fitted = 0.5 * ((c - a) + (d - b))
    np.testing.assert_allclose(reader + fitted, d - a, rtol=0, atol=1e-12)
    return reader, fitted


def report(lock):
    assert study.study.sha(study.PATH) == lock
    old, later = score.load(study.LOCK)
    with np.load(study.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == study.LOCK and tuple(f["names"]) == study.NAMES
        p = f["p"]
        assert p.shape == (8, 2, 15746) and 0 <= p.min() <= p.max() <= 1
        np.testing.assert_array_equal(f["order"], study.permutation(later))
    for idx, k in ((0, "internal"), (3, "mixed")):
        np.testing.assert_allclose(p[idx], old[k][:, later], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(p[0], p[-1])
    _, _, matched, y, phase, novel = score.prev.direct.load()
    groups = score.groups(later, matched, phase, novel)
    draws = score.prev.paired.draws()
    risk = (p - y[later]) ** 2
    joint = mix(risk)
    a, b, c, d = joint[:4]
    reader, fitted = distribute(a, b, c, d)
    gains = {k: v - a for k, v in zip(study.NAMES[1:-1], joint[1:-1], strict=True)}
    gains.update({"reader": reader, "fit": fitted})
    rows = {}
    for key, value in gains.items():
        delta = np.zeros_like(y, dtype=float)
        delta[later] = value
        rows[key] = {
            k: score.prev.paired.estimate(delta, draws, g) for k, g in groups.items()
        }
    ref = study.PATH.with_name("rtm-autoresearch-1883-temporal.json")
    assert study.study.sha(ref) == REF
    oldgain = json.loads(ref.read_bytes())["results"]["mixture"]["gains"]["mixed"]
    for k, v in rows["mixed"].items():
        assert abs(v["mean"] - oldgain[k]["mean"]) < 1e-11
    free = mix(np.maximum(risk[1:2] - risk[:1], 0.0))[0]
    shared = np.maximum(b - a, 0.0)
    assert (free + 1e-12 >= shared).all()

    def panel(z):
        delta = np.zeros_like(y, dtype=float)
        delta[later] = z
        return (delta.sum((1, 2)) / later.sum((1, 2))).tolist()

    bound = panel(free)
    ok = (
        abs(rows["toMixed"]["later"]["mean"]) < 0.00005
        and rows["swapPast"]["fault"]["mean"] > 0 > rows["swapPast"]["change"]["mean"]
        and max(bound) < 0.0005
    )
    return {
        "run": 1885,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "effects": rows,
        "oracleFree": bound,
        "oracleShared": panel(shared),
        "predictionMet": bool(ok),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
