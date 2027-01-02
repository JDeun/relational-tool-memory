"""R8971. Compare learned cohort information and analytic source probabilities."""

import numpy as np
import rtm_repair_memodaycohort_data as data
import rtm_repair_memodaymigration_data as old

SEED = 896806
SHAPE = (3, 128, 6, 64)


def _panel(row, key, shape, *, probability=False):
    x = row[key]
    if (
        x.shape != shape
        or x.dtype.kind not in ("f" if probability else "biu")
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 1).any()
    ):
        raise ValueError(f"Invalid {key} panel")
    return x.astype(np.float64, copy=False) if probability else x


def _paired(hits):
    """Use one resampling plan for every regime and every comparison."""
    difference = hits[:, :, :1] - hits
    draws = np.random.default_rng(SEED).integers(128, size=(4096, 128))
    weights = np.zeros((4096, 128), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    means = difference.transpose(0, 2, 1) @ weights.T / 128
    ci = np.quantile(means, (0.025, 0.975), axis=-1).transpose(1, 2, 0)
    return difference.mean(1), ci


def summarize(obs, lock, truth):
    source = _panel(truth, "source", (3, 128, 64))[:, :, None]
    changed = _panel(obs, "changed", (128, 64))[None, :, None]
    pred = _panel(lock, "pred", SHAPE)
    prob = _panel(lock, "prob", SHAPE, probability=True)
    progress = _panel(lock, "progress", (3, 128, 4, 64), probability=True)
    correct = pred == source
    hits = correct.sum(-1)
    brier = np.square(prob - source).mean(-1)
    mean_brier = brier.mean(1)
    delta, ci = _paired(hits)
    beats = (delta >= 0.5) & (ci[..., 0] > 0)
    return {
        "hits": hits,
        "changedHits": (correct & (changed == 1)).sum(-1),
        "brier": brier,
        "meanHits": hits.mean(1),
        "meanBrier": mean_brier,
        "delta": delta,
        "ci": ci,
        "meanProgress": ((progress > 0.5) == source).sum(-1).mean(1),
        "poolPass": beats[:, 1:4].all(1),
        "analyticPass": beats[:, 4] & (mean_brier[:, 0] < mean_brier[:, 4]),
    }


def report():
    obs, lock = old.read(8964), data.read(8970)
    return {
        "run": 8971,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8964, 8970)],
        "seed": SEED,
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": (
            "Regime, world and method. Differences in correct sources per world "
            "subtract each method from the full model. Progress counts correct "
            "sources after zero through three checks per group. Analytic success "
            "requires a lower Brier score than the mixed analytic method."
        ),
    }, summarize(obs, lock, old.labels(obs["seeds"]))


if __name__ == "__main__":
    data.io.save(data.file(8971, "score"), *report())
