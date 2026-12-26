"""R946. Attribute the effects of expanded opportunities at a fixed two-reply budget."""

import json

import numpy as np
import rtm_twin_selection as test
import torch

run, b, trial = test.run, test.b, test.trial
names = ("original", *test.NAMES)


def first_difference(steps, replies):
    assert steps.shape == replies.shape == (4, 2, 16, 2)
    assert (np.diff(steps, axis=-1) > 0).all() and steps.min() >= 0 and steps.max() < 64
    assert np.isin(replies, [0, 1]).all()
    agree = replies[:, 0] == replies[:, 1]
    np.testing.assert_array_equal(steps[:, 0, :, 0], steps[:, 1, :, 0])
    np.testing.assert_array_equal(
        steps[:, 0, :, 1][agree[..., 0]], steps[:, 1, :, 1][agree[..., 0]]
    )
    return np.where(
        agree[..., 0], np.where(agree[..., 1], 64, steps[:, 0, :, 1]), steps[:, 0, :, 0]
    )


def comparison(loss, coverage, total, name, ref):
    delta = (loss[ref] - loss[name]).mean((1, 3))
    idx = np.random.default_rng(93701).integers(16, size=(50000, 4, 16))
    bounds = np.quantile(
        delta[np.arange(4)[None, :, None], idx].mean((1, 2)), [0.025, 0.975]
    )
    difference = coverage[name] - coverage[ref]
    by = difference / total
    gain = difference.sum() / total.sum()
    return {
        "gain": float(delta.mean()),
        "bounds": bounds.tolist(),
        "byFamily": by.tolist(),
        "coverageGain": float(gain),
        "pass": bool(
            gain >= 0.05 and by.min() >= 0 and delta.mean() >= 0.0005 and bounds[0] > 0
        ),
    }


def report():
    lock = b.fresh.read(test.LOCK)
    data, key = run.published()
    assert lock["run"] == 946 and lock["source"] == key
    assert lock["extra"] == trial.digest(b.fresh.read(test.opportunity.raw))
    assert lock["training"] == trial.digest(json.loads(test.PRICES.read_bytes()))

    def paired(x):
        return np.asarray(x).reshape(2, 4, 16, -1).swapaxes(0, 1)

    y, phase = [], []
    for v in run.versions:
        entry = data["entries"][str(v)]
        labels, types, _ = run.signed.decode(
            v, entry, b.fresh.read(run.target(v)), key, run.twins.active
        )
        y.append(labels[:16])
        phase.append(types[:16])
    y, phase = paired(y), paired(phase)
    different = y[:, 0] != y[:, 1]
    total = different.sum((1, 2))
    assert total.tolist() == [107, 117, 114, 113]
    loss, coverage, policies = {}, {}, {}
    for name in names:

        def field(k, name=name):
            return paired([[row[name][k] for row in block] for block in lock["sets"]])

        steps, replies, pred = (field(k) for k in ("steps", "replies", "p"))
        first = first_difference(steps, replies)
        unseen = np.arange(64) < first[..., None]
        assert np.isin(
            phase[:, 0][~unseen & (np.arange(64) == first[..., None])], [1, 2]
        ).all()
        assert pred.shape == y.shape and pred.min() >= 0 and pred.max() <= 1
        np.testing.assert_array_equal(pred[:, 0][unseen], pred[:, 1][unseen])
        coverage[name] = (different & ~unseen).sum((1, 2))
        loss[name] = (pred - y) ** 2
        policies[name] = {
            "brier": float(loss[name].mean()),
            "covered": int(coverage[name].sum()),
            "coverage": float(coverage[name].sum() / total.sum()),
            "byFamily": (coverage[name] / total).tolist(),
            "meanSteps": steps.mean((0, 1, 2)).tolist(),
            "ruleBrier": float(loss[name][phase == 1].mean()),
            "faultBrier": float(loss[name][phase == 2].mean()),
        }
    previous = json.loads((test.root / "rtm-autoresearch-937-twins.json").read_bytes())[
        "byPolicy"
    ]["value"]
    for k in ("brier", "coverage", "faultBrier", "ruleBrier"):
        assert abs(previous[k] - policies["original"][k]) < 1e-12
    contrasts = {
        f"{name}-{ref}": comparison(loss, coverage, total, name, ref)
        for name in test.NAMES
        for ref in ("original", "value")
        if ref != name
    }
    return {
        "run": 946,
        "newTargets": 0,
        "heldTargets": 8192,
        "inputs": trial.digest(lock),
        "policies": policies,
        "comparisons": contrasts,
        "pass": all(contrasts[f"contrast-{n}"]["pass"] for n in ("original", "value")),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
