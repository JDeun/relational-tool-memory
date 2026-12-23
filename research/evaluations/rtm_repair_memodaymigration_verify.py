"""R8967. Recount source changes, repeated probes and paired world effects."""

import numpy as np
import rtm_repair_memodaymigration_data as data

SHAPE = (3, 128, 7, 64)
FREE, DISTINCT, INDEPENDENT, NO_RELATION = 3, 2, 5, 6


def _check(x, shape, kind, upper, name):
    if (
        x.shape != shape
        or x.dtype.kind not in kind
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > upper).any()
    ):
        raise ValueError(f"Invalid {name} panel")


def _effects(hits):
    # Keep every method and all three regimes paired on the same 128 worlds.
    diffs = hits[:, :, FREE, None] - hits
    draws = np.random.default_rng(896404).integers(128, size=(4096, 128))
    packed = draws + 128 * np.arange(len(draws))[:, None]
    frequencies = np.bincount(packed.ravel(), minlength=draws.size).reshape(draws.shape)
    totals = np.sort(diffs.transpose(0, 2, 1) @ frequencies.T, axis=-1)
    # Linear interpolation at ranks 2.5% and 97.5%, still in hit counts.
    bounds = []
    for tail in (1, 39):
        i, r = divmod((len(draws) - 1) * tail, 40)
        bounds.append(((40 - r) * totals[..., i] + r * totals[..., i + 1]) / (40 * 128))
    return diffs.sum(axis=1) / 128, np.stack(bounds, axis=-1)


def verify(obs, lock, truth, score):
    source, changed = truth["source"], obs["changed"]
    pred, prob, actions = (lock[k] for k in ("pred", "prob", "actions"))
    _check(source, (3, 128, 64), "biu", 1, "source")
    _check(changed, (128, 64), "biu", 1, "changed")
    _check(pred, SHAPE, "biu", 1, "pred")
    _check(prob, SHAPE, "f", 1, "prob")
    _check(actions, (3, 128, 7, 8, 3), "iu", 7, "actions")

    incorrect = source[:, :, None, :] != pred
    hits = 64 - np.count_nonzero(incorrect, axis=-1)
    changed_hits = np.count_nonzero(
        ~incorrect & (changed[None, :, None, :] == 1), axis=-1
    )
    p = prob.astype(np.float64, copy=False)
    residual = np.where(source[:, :, None, :] == 1, 1 - p, p)
    brier = np.einsum("...i,...i->...", residual, residual) / 64

    # Probe two can repeat probe one. Probe three can repeat either, only once.
    a, b, c = np.moveaxis(actions, -1, 0)
    repeats = np.count_nonzero(b == a, axis=-1) + np.count_nonzero(
        (c == a) | (c == b), axis=-1
    )
    delta, ci = _effects(hits)
    pool = np.ones(3, dtype=bool)
    for arm in (INDEPENDENT, NO_RELATION):
        pool &= (delta[:, arm] >= 0.5) & (ci[:, arm, 0] > 0)
    retry = (delta[:, DISTINCT] >= 0.25) & (ci[:, DISTINCT, 0] > 0)
    checked = {
        "hits": hits,
        "changedHits": changed_hits,
        "brier": brier,
        "repeatCalls": repeats,
        "meanHits": hits.sum(axis=1) / 128,
        "meanBrier": brier.sum(axis=1) / 128,
        "meanRepeat": repeats.sum(axis=1) / 128,
        "delta": delta,
        "ci": ci,
        "poolPass": pool,
        "retryPass": retry,
    }
    if checked.keys() != score.keys():
        raise ValueError("Missing or unknown migration score field")
    for key, value in checked.items():
        np.testing.assert_equal(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    obs, lock, score = map(data.read, range(8964, 8967))
    checked = verify(obs, lock, data.labels(obs["seeds"]), score)
    return {
        "run": 8967,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8964, 8967)],
        "layout": (
            "Shared, mixed and independent changes. Recounts all methods on "
            "each world and checks free probing against independent and "
            "relation-free controls for pooling, and distinct probes for retries."
        ),
    }, {
        "reproduced": np.ones(3, dtype=bool),
        "poolPass": checked["poolPass"],
        "retryPass": checked["retryPass"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8967, "verify"), *report())
