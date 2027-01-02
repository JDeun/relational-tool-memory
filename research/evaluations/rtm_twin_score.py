"""R937–944. Score intrinsic ambiguity separately from the quality of the predictor."""

import numpy as np
import rtm_twin_paths as paths


def calculate(y, phase, prediction, cutoffs):
    assert y.shape == phase.shape == (4, 2, 32, 64) and np.isin(y, [0, 1]).all()
    dynamic = (phase[:, 0] == 1) | (phase[:, 0] == 2)
    assert not dynamic[:, 16:].any()
    np.testing.assert_array_equal(phase[:, 1], np.array([0, 2, 1, 4, 3])[phase[:, 0]])
    diff = y[:, 0] != y[:, 1]
    assert not (diff & ~dynamic).any()
    total = diff.sum((1, 2))
    assert (total > 0).all()
    clock = np.arange(64)
    rows, losses = {}, {}
    for key, v in prediction.items():
        assert (
            v.shape[:3] == (4, 2, 32)
            and v.shape[-1] == 64
            and 0 <= v.min() <= v.max() <= 1
        )
        assert v.shape[3] == (28 if key == "random" else 1)
        seen = clock >= cutoffs[key][..., None]
        assert seen.shape == v[:, 0].shape
        np.testing.assert_array_equal(v[:, 0][~seen], v[:, 1][~seen])
        wrong = diff[:, :, None, :] & ~seen
        errors = (v - y[:, :, :, None, :]) ** 2
        mean = errors.mean(1)
        np.testing.assert_allclose(
            mean[wrong], 0.25 + (v[:, 0][wrong] - 0.5) ** 2, rtol=0, atol=1e-13
        )
        loss = errors.mean(-2)
        losses[key] = loss
        unseen = wrong.mean(2).sum((1, 2))
        effective = 1 - unseen / total
        bound = float(unseen.sum() * 0.25 / (4 * 16 * 64))
        result = float(loss[:, :, :16].mean())
        assert result >= bound - 1e-14
        rows[key] = {
            "coverage": float(1 - unseen.sum() / total.sum()),
            "familyCoverage": effective.tolist(),
            "unresolved": float(unseen.sum()),
            "lowerBound": bound,
            "brier": result,
            "allPairsLowerBound": bound / 2,
            "stableBrier": float(loss[:, :, 16:].mean()),
            "ruleBrier": float(loss[phase == 1].mean()),
            "faultBrier": float(loss[phase == 2].mean()),
            "onDifferent": float(loss.mean(1)[diff].mean()),
        }
    delta = losses["random"] - losses["value"]
    paired = delta[:, :, :16].mean((1, 3))
    ix = np.random.default_rng(93701).integers(16, size=(50000, 4, 16))
    limits = np.quantile(
        paired[np.arange(4)[None, :, None], ix].mean((1, 2)), [0.025, 0.975]
    )
    a, c = rows["value"], rows["random"]
    by = np.array(a["familyCoverage"]) - c["familyCoverage"]
    coverage = a["coverage"] - c["coverage"]
    return {
        "different": total.tolist(),
        "byPolicy": rows,
        "coverageGain": coverage,
        "byFamily": by.tolist(),
        "gain": float(paired.mean()),
        "bounds": limits.tolist(),
        "pass": bool(
            coverage >= 0.05
            and by.min() >= 0
            and paired.mean() >= 0.0005
            and limits[0] > 0
        ),
    }


def evaluate(doc, y):
    cells = [doc["entries"][str(v)]["cells"] for v in paths.versions]
    evidence = [doc["audit"][str(v)] for v in paths.versions]

    def read(groups, k):
        a = np.asarray([[row[k] for row in g] for g in groups])
        return a.reshape(2, 4, 32, *a.shape[2:]).swapaxes(0, 1)

    phase = read(evidence, "phase")
    pred = {k: read(cells, k)[:, :, :, None, :] for k in ("none", "all")}
    p = read(cells, "p")
    pred["random"] = p
    chosen = np.array(doc["selected"]).reshape(2, 4, 32).swapaxes(0, 1)
    pred["value"] = np.take_along_axis(p, chosen[..., None, None], axis=3)
    times = paths.paired(doc)
    replies = read(evidence, "replies")
    delta = np.where(replies[:, 0] != replies[:, 1], read(cells, "steps")[:, 0], 64)
    all_pairs = delta[..., np.asarray(paths.p.PAIRS)].min(-1)
    cutoffs = {
        "none": np.full((4, 32, 1), 64),
        "all": times[..., 1:2],
        "value": times[..., 0:1],
        "random": all_pairs,
    }
    return calculate(y, phase, pred, cutoffs)
