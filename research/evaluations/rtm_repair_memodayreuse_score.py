"""R8558. Charge every rebuild and compare paired unseen policy decisions."""

import numpy as np
import rtm_repair_memodayreuse_data as data
import rtm_repair_memodayreuse_stats as stats
from rtm_repair_memodayreuse_policy import stack

SEED = 855804


def coupled(cells):
    if cells.shape != (2, 2, 5, 32, 32):
        raise ValueError("Expected model, metric, reader, family and order")
    gaps = cells[:, :, [2]] - cells[:, :, [0, 4]]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(32, size=(4096, 2, 32))
    counts = np.zeros((4096, 2, 32))
    np.add.at(
        counts, (np.arange(4096)[:, None, None], np.arange(2)[None, :, None], draws), 1
    )
    samples = (
        np.einsum("di,abcij,dj->dabc", counts[:, 0], gaps, counts[:, 1], optimize=True)
        / 1024
    )
    return gaps.mean(axis=(-2, -1)), np.moveaxis(
        np.quantile(samples, (0.025, 0.975), axis=0), 0, -1
    )


def grade(prediction, canonical, pairs):
    if (
        prediction.shape != (2, 256, 5, 32)
        or pairs.shape != (32, 2)
        or (pairs[:, 0] == pairs[:, 1]).any()
    ):
        raise ValueError("Invalid evaluation panel")
    np.testing.assert_array_equal(np.sort(canonical), np.arange(256))
    side = (canonical // 2 % 2) ^ (canonical % 2)
    target = pairs[:, side].T
    correct = prediction == target[None, :, None, :]
    right = correct[:, canonical.argsort()].reshape(2, 32, 2, 2, 2, 5, 32)
    both = right.all(axis=3)
    cells = np.stack(
        (right.mean(axis=(2, 3, 4)), both.mean(axis=(2, 3))), axis=1
    ).transpose(0, 1, 3, 2, 4)
    delta, interval = coupled(cells)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "target": target,
        "accuracy": cells.mean(axis=(-1, -2)),
        "byPolicy": np.stack(
            [correct[:, side == s].mean(axis=(1, 3)) for s in (0, 1)], axis=1
        ),
        "delta": delta,
        "accuracyInterval": interval,
        "passed": passed,
        "advantage": passed.all(axis=(1, 2)),
    }


def report():
    canonical = np.random.default_rng(data.SHUFFLE).permutation(256)
    prior = data.read(8557)
    versions = data.read(8554)["versions"]
    out = grade(prior["prediction"], canonical, versions[0])
    raw = [data.read(n) for n in (8555, 8556)]
    out.update(stack([stats.cost(x, canonical // 8) for x in raw]))
    out.update({k: v for k, v in prior.items() if k != "prediction"})
    out["stateBytes"] = np.stack([x["sizes"].max(0) for x in raw])
    lo, hi = out["interval"][..., 0], out["interval"][..., 1]
    out["faster"] = (out["change"] < -5) & (hi < 0)
    out["clear"] = (abs(out["change"]) > 5) & ((hi < 0) | (lo > 0))
    out["firstFaster"] = np.where(
        out["faster"], np.array(stats.HORIZONS)[None, None, :, None], 999
    ).min(axis=2)
    out["firstFaster"][out["firstFaster"] == 999] = 0
    out["reuse"] = (
        out["equivalent"][:, 1]
        & out["faster"][:, 1, 3, 1]
        & (out["change"][:, 1, 3, 1] <= -20)
    )
    return {
        "run": 8558,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8554, 8555, 8556, 8557)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "horizons": stats.HORIZONS,
        "comparisons": stats.COMPARISONS,
        "bootstrap": [stats.SEED, SEED],
        "layout": "Cost by model, encoding included then excluded, cumulative request count and arm or contrast. firstFaster zero if no qualifying checkpoint. Require parity for reuse. Accuracy by model, overall then paired, arm plus memory off. Contrast online RTM against online direct then off. ByPolicy separates honor versus ignore.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8558, "score"), *report())
