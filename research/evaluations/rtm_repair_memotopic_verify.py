"""R8091. Rebuild service relationships, nine comparators and provider-level gates."""

import numpy as np


def _worlds(d):
    g, task, order, question = np.indices((64, 2, 2, 2)).reshape(4, -1)
    match = order ^ question
    np.testing.assert_array_equal(d["group"], g)
    np.testing.assert_array_equal(d["site"], np.where(g < 32, "north", "south"))
    np.testing.assert_array_equal(d["language"], np.where(g % 32 < 16, "en", "ko"))
    np.testing.assert_array_equal(d["match"], match)
    np.testing.assert_array_equal(d["query"], d["query"][8 * g + question])
    np.testing.assert_array_equal(d["transport"], d["transport"][8 * g])
    rows = np.arange(512)
    for index in (0, 1):
        np.testing.assert_array_equal(
            d["cards"][:, index], d["cards"][8 * g, index ^ order]
        )
    keys = d["keys"]
    if (
        keys.shape != (512, 8)
        or keys.dtype.kind not in "iu"
        or not np.isin(keys, (0, 1)).all()
    ):
        raise ValueError("Expected eight public bits per request")
    past, current, probe, pref = keys[:, :4].astype(int).T
    np.testing.assert_array_equal(d["preferred"], np.where(pref, "slate", "amber"))
    np.testing.assert_array_equal(pref, pref[8 * g])
    np.testing.assert_array_equal(past, past[8 * g])
    audits = keys[:, 4:].reshape(512, 2, 2)
    for index in (0, 1):
        np.testing.assert_array_equal(audits[:, index], audits[8 * g, index ^ order])
    reversed_history = audits[..., 0] != audits[..., 1]
    np.testing.assert_array_equal(reversed_history.sum(1), np.ones(512))
    # The corresponding service determines whether the old target bit still holds.
    seven = past[:, None] != reversed_history
    mode = np.where(task == 0, current[8 * g], 2 + seven[rows, match])
    np.testing.assert_array_equal(current, mode != 0)
    np.testing.assert_array_equal(probe, mode != 1)
    np.testing.assert_array_equal(d["mode"], mode)
    limits = np.empty((512, 2), int)
    limits[rows, pref] = np.array([8, 4, 6, 7])[mode]
    limits[rows, 1 - pref] = np.where(mode == 0, 4, 8)
    allowed = np.arange(1, 9) <= limits[..., None]
    utility = limits - 3 * (np.arange(2) != pref[:, None])
    lane = utility.argmax(1)
    target = np.column_stack((lane, limits[rows, lane]))
    np.testing.assert_array_equal(d["allowed"], allowed)
    np.testing.assert_array_equal(d["target"], target)
    return allowed, target, 6 + seven


def _direct(sim, keys, quantities, north):
    """Recover northern feature selection and ridge by augmented least squares."""
    differences = sim[:, 0].astype(float) - sim[:, 1].astype(float)
    ambiguous = keys[:, 1:3].all(1)
    idx = np.flatnonzero(ambiguous[:256])
    train = differences[idx]
    labels = north[idx, 1]
    first = quantities[idx, 0, None]
    winners = np.where(train == 0, 6, np.where(train > 0, first, 13 - first))
    channel = np.count_nonzero(winners == labels[:, None], axis=0).argmax()
    rms = np.sqrt(np.mean(np.square(train), axis=0))
    scale = np.divide(1, rms, where=rms > 1e-12, out=np.zeros_like(rms))
    design = train * scale
    signs = np.where(first[:, 0] == labels, 1.0, -1.0)
    coef = np.linalg.lstsq(
        np.vstack((design, np.eye(6))), np.r_[signs, np.zeros(6)], rcond=None
    )[0]
    south = differences[256:]
    scaled = south * scale
    ridge = scaled @ coef
    # Resolve floating-point cancellations using the frozen normal-equation
    # convention. A mathematically exact tie must use the lower quantity.
    if np.any(abs(ridge) < 1e-12):
        reference = np.linalg.solve(design.T @ design + np.eye(6), design.T @ signs)
        ridge = np.where(abs(ridge) < 1e-12, scaled @ reference, ridge)
    margin = np.column_stack((south, south[:, channel], scaled.sum(1), ridge))
    choice = np.take_along_axis(quantities[256:], (margin < 0).astype(int), axis=1)
    amount = np.where(ambiguous[256:, None], np.where(margin == 0, 6, choice), 8)
    route = keys[256:, 3] ^ (keys[256:, 2] == 0)
    return np.stack((np.broadcast_to(route[:, None], amount.shape), amount), axis=-1)


def _contrasts(wins):
    return wins[..., 0, None] - np.stack(
        (wins[..., 2], wins[..., 8:].max(axis=-1)), axis=-1
    )


def _interval(complete):
    indices = np.random.default_rng(808602).integers(32, size=(4096, 32))
    frequency = np.zeros((4096, 32), int)
    np.add.at(frequency, (np.arange(4096)[:, None], indices), 1)
    # Maximize across the nine direct columns separately on each resample.
    wins = np.einsum("bg,mga->bma", frequency, complete)
    quantiles = np.quantile(_contrasts(wins), [0.025, 0.975], axis=0)
    return np.moveaxis(quantiles, 0, -1) / 32


def _gates(wins, obvious, restored, interval):
    margin = 100 * (wins[:, :1] - wins)
    passed = (
        (wins[:, 0] >= 24)
        & (margin[:, [1, 5]] >= 10 * 32).all(1)
        & (100 * obvious[:, 0] >= 95 * 128)
        & (100 * (obvious[:, 1] - obvious[:, 0]) <= 128)
        & restored
    )
    both = passed & (margin[:, [3, 4]] >= 2 * 32).all(1)
    internal = (
        both & (100 * _contrasts(wins) >= 5 * 32).all(1) & (interval[..., 0] > 0).all(1)
    )
    return {"pass": passed, "both": both, "internal": internal}


def verify(d, y, z):
    allowed, target, quantities = _worlds(d)
    sim = y["sim"]
    if (
        sim.shape != (2, 512, 2, 6)
        or not np.isfinite(sim).all()
        or (abs(sim) > 1.00001).any()
    ):
        raise ValueError("Unexpected cosine similarities")
    direct = np.stack([_direct(s, d["keys"], quantities, target[:256]) for s in sim])
    if y["direct"].dtype.kind not in "iu":
        raise ValueError("Expected integer direct actions")
    np.testing.assert_array_equal(y["direct"], direct)
    pred = y["pred"]
    if (
        pred.shape != (2, 256, 8, 2)
        or pred.dtype.kind not in "iu"
        or not np.isin(pred[..., 0], (0, 1)).all()
        or not np.isin(pred[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Invalid constrained action")
    if "laneLogits" in y or "amountLogits" in y:
        for i, (name, width) in enumerate((("laneLogits", 2), ("amountLogits", 8))):
            logits = y[name]
            if (
                logits.shape != (*pred.shape[:-1], width)
                or not np.isfinite(logits).all()
            ):
                raise ValueError("Unexpected constrained logits")
            np.testing.assert_array_equal(
                pred[..., i], logits.argmax(-1) + i, err_msg=name
            )
    actions = np.concatenate((pred, direct), axis=2)
    approved = allowed[
        np.arange(256, 512)[:, None], actions[..., 0], actions[..., 1] - 1
    ]
    correct = approved & (actions == target[256:, None]).all(-1)
    ambiguous = d["mode"][256:] >= 2
    clear = correct[:, ~ambiguous].sum(1)
    complete = np.empty((2, 32, 17), bool)
    for provider in range(32):
        members = ambiguous & (d["group"][256:] == provider + 32)
        complete[:, provider] = correct[:, members].all(1)
    wins = complete.sum(axis=1)
    interval = _interval(complete)
    flipped = (pred[:, :, 0] != pred[:, :, 6]).any(-1)
    restored = (pred[:, :, 0] == pred[:, :, 7]).all((1, 2))
    result = {
        "approved": approved,
        "correct": correct,
        "accuracy": correct.mean(1),
        "approval": approved.mean(1),
        "clear": clear / 128,
        "complete": complete,
        "rate": wins / 32,
        "byLanguage": np.stack(
            [complete[:, :16].mean(1), complete[:, 16:].mean(1)], axis=1
        ),
        "flip": np.stack(
            [flipped[:, ~ambiguous].sum(1), flipped[:, ambiguous].sum(1)], axis=1
        ),
        "restored": restored,
        "delta": _contrasts(wins) / 32,
        "interval": interval,
        **_gates(wins, clear, restored, interval),
    }
    for key, expected in result.items():
        if z[key].shape != expected.shape or z[key].dtype.kind != expected.dtype.kind:
            raise ValueError(f"Unexpected {key} shape or dtype")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                z[key], expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(z[key], expected, err_msg=key)
    return result


def report(*, save=False):
    import rtm_repair_memotopic_data as p

    d = p.io.load(p.DEST, p.PINS[8086])
    y = p.io.load(p.file(8089, "policy"), p.PINS[8089])
    z = p.io.load(p.file(8090, "score"), p.PINS[8090])
    result = verify(d, y, z)
    meta = {
        "run": 8091,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8086, 8089, 8090)],
        "layout": "Reconstruct both audit directions, lane utilities and all nine direct actions. Verify provider-level outcomes and paired intervals, reselecting the strongest direct comparator in each resample.",
    }
    if save:
        p.io.save(p.file(8091, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
