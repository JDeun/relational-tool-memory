"""R1038. Change occurrence prevalence without changing conditional onset or duration."""

import argparse

import numpy as np
import rtm_age_score as score
import torch

b, digest, root = score.b, score.digest, score.root
PATH = root / "rtm-autoresearch-1038-forecasts.json.gz"


def cumulative(h):
    # The first prediction precedes the first possible change.
    return np.r_[0.0, 1 - np.cumprod(1 - h[:-1])]


def adjust(state, f, chance):
    assert 0 < f[-1] < 1 and 0 <= chance <= 1
    c = chance / f[-1]
    z = state * c
    z[..., 0, :] = state[..., 0, :] * ((1 - c * f) / (1 - f))[:, None]
    normal = z.sum((-1, -2), keepdims=True)
    assert normal.min() > 0 and z.min() >= 0
    return z / normal


def prepare():
    states = score.frozen()
    h, _ = score.forecast.learn()
    fixed, learned = [cumulative(h[i, 0]) for i in (2, 3)]
    outputs = {}
    for name, x in states.items():
        a = x[..., 2, :, :, :]
        d = x[..., 3, :, :, :]
        np.testing.assert_allclose(
            adjust(d, learned, learned[-1]), d, rtol=0, atol=1e-12
        )
        low = adjust(d, learned, fixed[-1])
        high = adjust(a, fixed, learned[-1])
        outputs[name] = {
            k: z[..., 1].sum(-1).clip(0, 1).tolist()
            for k, z in (("low_learned", low), ("high_fixed", high))
        }
    return {
        "run": 1038,
        "source": score.SOURCE,
        "low": float(fixed[-1]),
        "high": float(learned[-1]),
        "outputs": outputs,
    }


def read():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    added = score.forecasts(score.frozen())
    for name, values in doc["outputs"].items():
        added[name].update({k: np.asarray(v) for k, v in values.items()})
    return doc, added


def report():
    doc, added = read()
    inputs = score.controls()
    stats = {}
    for name, (p, y, phase) in inputs.items():
        group = phase.max(-1) > 0
        stats[name] = {}
        for key, pred in added[name].items():
            delta = ((p["apply"] - y) ** 2 - (pred - y) ** 2).mean(-1)
            stats[name][key] = {
                "dynamic": float(delta[group].mean()),
                "stable": float(delta[~group].mean()) if (~group).any() else None,
            }
    return {
        "run": 1038,
        "forecasts": digest(doc),
        "newTargets": 0,
        "heldTargets": 12288,
        "low": doc["low"],
        "high": doc["high"],
        "vsApply": stats,
        **score.evaluate(inputs, added, "low_learned", "age_both"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row), row["low"], row["high"])
    else:
        b.decoder.print_report(report())
