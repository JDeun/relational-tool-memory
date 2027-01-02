"""R1607. Decay each retained judgment by subsequent changes in cause probabilities."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_utility_internal as internal
import torch

b, timing, score = internal.b, internal.timing, internal.score
activity = score.prior.study
review, timed = activity.review, activity.timed
PATH = internal.root / "rtm-autoresearch-1607-decay.json.gz"
NAMES = ("observed", "constant", "lag", "full", "current")


def variation(rows):
    before, after = (
        np.asarray([r[k] for r in rows]).reshape(-1, 64, 3, 2).sum(-1)
        for k in ("before", "x")
    )
    d = 0.5 * abs(after - before).sum(-1)
    d[:, 0] = 0
    assert d.min() >= 0 and d.max() <= 1 + 1e-12
    return d.clip(0, 1)


def retention(d, mean):
    n = len(d)
    assert d[0] == 0 and 0 <= d.min() <= d.max() <= 1 and 0 <= mean <= 1
    rate = np.stack((d, np.full(n, mean), np.r_[0.0, d[:-1]], np.zeros(n), np.ones(n)))
    # Row t holds the surviving fractions from times j <= t.
    remain = np.zeros((len(rate), n, n))
    for t in range(n):
        remain[:, t, t] = 1
        if t:
            remain[:, t, :t] = remain[:, t - 1, :t] * (1 - rate[:, t, None])
    return remain


def predict(cells, s, weights):
    delta = (s[..., 1:] - s[..., :1]).transpose(0, 2, 1)
    return review.predict(
        *cells, weights[None, :, :, None, :] * delta[:, None, None, :, :]
    )


def prepare(folder):
    data, _ = timing.read()
    mean = float(variation(data["sets"][:4])[:, 1:].mean())
    distances = variation(data["sets"][4:])
    old = b.fresh.read(activity.PATH)
    assert timing.digest(old) == score.prior.LOCK
    source = b.fresh.read(activity.source.study.PATH)
    assert timing.digest(source) == activity.source.LOCK
    _, _, _, signals, _, hashes = review.trial.raw.inputs()
    assert hashes == old["proofs"]
    mix, base = timed.inputs()
    ratio = timed.ratios(mix)
    values = np.asarray(source["predictions"]).reshape(384, 64, 5)
    streams = np.stack(list(signals.values())).reshape(5, 384, 64, 3)
    outputs = np.empty((5, 384, 5, 64))
    changed = np.zeros(5, int)
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        none, paths, _ = review.spans(row)
        idle, live, _ = timed.adjust(none, paths, ratio)
        cells = activity.indicator(idle, live)
        weights = retention(distances[g], mean)
        s = streams[:, g]
        p = predict(cells, s, weights)
        outputs[:, g] = activity.mix(values[g], p)
        undo = s.copy()
        undo[:, 31] = 0
        revoked = predict(cells, undo, weights[:1])[:, 0]
        undo[:, 31] = s[:, 31]
        restored = predict(cells, undo, weights[:1])[:, 0]
        np.testing.assert_allclose(restored, p[:, 0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(revoked[:, :31], p[:, 0, :31], atol=1e-12, rtol=0)
        changed += (
            abs(outputs[:, g, 0] - activity.mix(values[g], revoked)) > 1e-12
        ).sum(-1)
    assert g == 383 and changed.min() > 0 and 0 <= outputs.min() <= outputs.max() <= 1
    models = {}
    for j, m in enumerate(signals):
        preds = {
            name: outputs[j, :, k].reshape(base.shape) for k, name in enumerate(NAMES)
        }
        for name in ("full", "current"):
            np.testing.assert_allclose(
                preds[name], old["models"][m]["predictions"][name], atol=1e-12, rtol=0
            )
        models[m] = {
            "changed": int(changed[j]),
            "outputs": {name: z.tolist() for name, z in preds.items()},
        }
    return {
        "run": 1607,
        "parent": score.prior.LOCK,
        "timing": timing.TRAIN,
        "mean": mean,
        "distance": distances.tolist(),
        "proofs": hashes,
        "models": models,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    result = prepare(parser.parse_args().folder)
    if not PATH.exists():
        b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(
        timing.digest(result),
        result["mean"],
        {m: v["changed"] for m, v in result["models"].items()},
    )
