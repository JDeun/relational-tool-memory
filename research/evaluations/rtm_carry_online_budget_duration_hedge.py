"""R5350. Predict each history using past evidence for competing memory rules."""

import json

import numpy as np
import rtm_carry_online_budget_duration_stream as stream
import torch

from research.runtime.rtm_duration_hedge import EXPERTS, PRIOR, predict

REG = "232f7e27c2c8f7ab041b3e87306862c0291e7952"
LOCK = "067bd1856c53cb633c9aef4348986ca01e0aaeb229645d0a1c45e071d46085bf"
NAMES = ("hedge", *stream.NAMES)


def simulate(x, seed):
    r = stream.sequences(x, seed)
    weights, q, scores = predict(r)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(weights.sum(0), 1, atol=1e-12, rtol=0)
    base = np.log(PRIOR)[:, None, None, None, None]
    expert = np.cumsum(scores[1:][EXPERTS], axis=-1)
    actual = np.cumsum(scores[0], axis=-1)
    expected = np.logaddexp.reduce(expert + base, axis=0)
    error = float(abs(actual - expected).max())
    assert error < 1e-10 and (actual + 1e-10 >= expert + base).all()
    for cut in (0, 1, 8, 16, 31):
        alt = r.copy()
        alt[..., cut:] = 1 - alt[..., cut:]
        w, p, s = predict(alt)
        for a, b in ((w, weights), (p, q)):
            np.testing.assert_array_equal(a[..., : cut + 1], b[..., : cut + 1])
        np.testing.assert_array_equal(s[..., :cut], scores[..., :cut])
    return (
        scores[..., 1:].mean((-2, -1)).transpose(1, 2, 0),
        q[..., 1:].mean((-2, -1)).transpose(1, 2, 0),
        error,
    )


def report(path=stream.f.ROOT / "rtm-autoresearch-5349-duration-stream.json"):
    assert stream.f.pred.sha(path) == LOCK
    old = json.loads(path.read_text())
    out = {}
    for stage, start in (("train", 5332), ("test", 5336)):
        entry = stream.phase(start, old["hashes"][stage], simulate, NAMES)
        for k in ("blocks", "meanPrior"):
            np.testing.assert_allclose(
                np.array(entry[k])[..., 1:], old[stage][k], atol=1e-10, rtol=0
            )
        entry["aboveDecay"] = all(
            v["decay"][1] is not None and v["decay"][1] > 0
            for v in entry["results"].values()
        )
        out[stage] = entry
    return {
        "run": 5350,
        "registration": REG,
        "reference": LOCK,
        "methods": NAMES,
        "prior": PRIOR.tolist(),
        "experts": [stream.NAMES[i] for i in EXPERTS],
        "seeds": old["seeds"],
        "draws": old["draws"],
        "repeats": old["repeats"],
        "exploratory": True,
        **out,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
