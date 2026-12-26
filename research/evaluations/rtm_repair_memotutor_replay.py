"""Independent reconstruction of the eight-candidate surrogate predictions."""

import numpy as np

_SIGNS = np.tile([-1.0, 1.0], 4)


def _records(d, choice):
    bits, train = d["bits"], d["train"]
    if (
        bits.shape != (256, 8, 5)
        or not np.isin(bits, (0, 1)).all()
        or train.shape != (128, 8)
        or not np.isin(train, (0, 1)).all()
        or choice.shape != (256,)
        or choice.dtype.kind not in "iu"
        or not ((0 <= choice) & (choice < 8)).all()
    ):
        raise ValueError("Invalid records or diagnostic indices")

    old, new, partner_old, partner_new, qty = bits.astype(np.int64).transpose(2, 0, 1)
    main = old ^ new
    partner = partner_old ^ partner_new
    state = 4 * qty + 2 * main + partner
    if not (np.sort(state, axis=1) == np.arange(8)).all():
        raise ValueError("Each sentence must contain all eight states")
    axes = np.stack((qty, main, partner, main == partner), axis=-1)
    contrast = np.repeat(2.0 * axes - 1, 2, axis=-1)

    # Infer a training rule by matching exactly the seven unqueried decisions.
    # Neither the observed decision nor a stored reply participates in this fit.
    keep = state[:128] != choice[:128, None]
    prediction = contrast[:128][keep] * _SIGNS > 0
    agrees = (prediction == train[keep, None]).reshape(128, 7, 8).all(axis=1)
    if not (agrees.sum(axis=1) == 1).all():
        raise ValueError("The seven decisions must identify one signed rule")
    label = agrees.argmax(axis=1).astype(np.int64)

    raw = np.empty((128, 8, 8, 6), np.float64)
    raw[..., 0] = contrast[128:]
    raw[..., 1] = _SIGNS
    raw[..., 2:] = 2.0 * bits[128:, :, None, :4] - 1
    return label, raw


def replay(d, x, params):
    """Return training labels and all three frozen test branches for each fit."""
    peak, probe = x["peak"], x["probe"]
    if (
        params.shape != (5, 4, 194)
        or params.dtype.kind != "f"
        or not np.isfinite(params).all()
        or peak.shape != (256, 4, 2)
        or peak.dtype.kind != "f"
        or not np.isfinite(peak).all()
        or probe.shape != (256, 4)
        or not np.isin(probe, (-1, 1)).all()
    ):
        raise ValueError("Invalid surrogate parameters or candidate evidence")
    label, raw = _records(d, x["choice"])
    prior = peak[128:].astype(np.float64).reshape(128, 8)
    probe_signs = np.repeat(probe[128:], 2, axis=1) * _SIGNS
    logits = np.empty((5, 4, 128, 3, 8), np.float64)
    pick = np.empty((5, 4, 128, 3), np.int64)

    for seed, arm in np.ndindex(5, 4):
        p = params[seed, arm].astype(np.float64, copy=False)
        matrix = p[2:146].reshape(6, 24)
        hidden = np.tanh(raw.reshape(-1, 6) @ matrix + p[146:170])
        values = (hidden @ p[170:]).reshape(128, 8, 8)
        for branch, reply in enumerate((0, -1, 1)):
            score = (32 * p[0]) * prior + (6 * p[1]) * reply * probe_signs
            pick[seed, arm, :, branch] = score.argmax(axis=1)
            mass = np.exp(score - score.max(axis=1, keepdims=True))
            weights = mass / mass.sum(axis=1, keepdims=True)
            logits[seed, arm, :, branch] = np.einsum("isk,ik->is", values, weights)
    return {"label": label, "logits": logits, "pick": pick}
