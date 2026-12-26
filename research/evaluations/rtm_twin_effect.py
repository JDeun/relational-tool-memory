"""R947. Exact decomposition of common prediction error and counterfactual separation."""

import json

import numpy as np
import rtm_twin_selection_score as score
import torch

run, b = score.run, score.b


def decompose(p, y):
    assert p.shape == y.shape and p.shape[1] == 2 and np.isin(y, [0, 1]).all()
    assert 0 <= p.min() <= p.max() <= 1
    common = (p.mean(1) - y.mean(1)) ** 2
    d = (p[:, 0] - p[:, 1]) / 2
    true = (y[:, 0] - y[:, 1]) / 2
    effect = (d - true) ** 2
    total = ((p - y) ** 2).mean(1)
    gain = 2 * d * true - d * d
    np.testing.assert_allclose(common + effect, total, atol=1e-12, rtol=0)
    np.testing.assert_allclose(true * true - effect, gain, atol=1e-12, rtol=0)
    return common, effect, gain, d * true


def interval(d):
    assert d.shape == (4, 16, 64)
    idx = np.random.default_rng(93701).integers(16, size=(50000, 4, 16))
    draw = d.mean(-1)[np.arange(4)[None, :, None], idx].mean((1, 2))
    return {
        "gain": float(d.mean()),
        "bounds": np.quantile(draw, [0.025, 0.975]).tolist(),
    }


def report():
    prior = json.loads(
        (score.test.root / "rtm-autoresearch-946-selection.json").read_bytes()
    )
    lock = b.fresh.read(score.test.LOCK)
    assert score.trial.digest(lock) == prior["inputs"]
    doc, key = run.published()
    assert key == lock["source"]

    def paired(v):
        return np.asarray(v).reshape(2, 4, 16, -1).swapaxes(0, 1)

    labels = []
    for v in run.versions:
        entry = doc["entries"][str(v)]
        y, _, _ = run.signed.decode(
            v, entry, b.fresh.read(run.target(v)), key, run.twins.active
        )
        labels.append(y[:16])
    y = paired(labels)
    different = y[:, 0] != y[:, 1]
    assert different.sum() == 451
    policies = {}
    parts = {}
    for n in score.names:

        def field(k, n=n):
            return paired([[row[n][k] for row in s] for s in lock["sets"]])

        p = field("p")
        seen = (
            np.arange(64)
            >= score.first_difference(field("steps"), field("replies"))[..., None]
        )
        np.testing.assert_array_equal(p[:, 0][~seen], p[:, 1][~seen])
        common, effect, gain, direction = decompose(p, y)
        useful = different & seen
        assert useful.sum() == prior["policies"][n]["covered"]
        assert abs((common + effect).mean() - prior["policies"][n]["brier"]) < 1e-12
        assert not (gain[~different] > 0).any()
        parts[n] = (common, effect)
        policies[n] = {
            "meanLoss": float(common.mean()),
            "effectLoss": float(effect.mean()),
            "separation": interval(gain),
            "differentContribution": float(np.where(different, gain, 0).mean()),
            "sameContribution": float(np.where(different, 0, gain).mean()),
            "visibleDifferent": int(useful.sum()),
            "right": int((direction[useful] > 0).sum()),
            "wrong": int((direction[useful] < 0).sum()),
            "tie": int((direction[useful] == 0).sum()),
        }
    comparisons = {}
    for ref in ("original", "value"):
        delta = tuple(a - c for a, c in zip(parts[ref], parts["contrast"], strict=True))
        total = interval(sum(delta))
        previous = prior["comparisons"][f"contrast-{ref}"]
        for field in ("gain", "bounds"):
            np.testing.assert_allclose(
                total[field], previous[field], rtol=0, atol=1e-12
            )
        comparisons[ref] = {
            "common": interval(delta[0]),
            "effect": interval(delta[1]),
            "total": total,
        }
    return {
        "run": 947,
        "source": prior["inputs"],
        "newTargets": 0,
        "heldTargets": 8192,
        "policies": policies,
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
