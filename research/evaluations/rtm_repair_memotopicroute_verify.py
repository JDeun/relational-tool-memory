"""R8094. Replay service selection separately from execution of both arguments."""

import numpy as np


def _equal(saved, expected, name):
    if saved.shape != expected.shape or saved.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Invalid {name} dimensions or dtype")
    if expected.dtype.kind == "f":
        np.testing.assert_allclose(
            saved, expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=name
        )
    else:
        np.testing.assert_array_equal(saved, expected, err_msg=name)


def _margins(capture, sim):
    _equal(capture["sim"], sim, "sim")
    if sim.shape != (512, 2, 6) or not np.isfinite(sim).all():
        raise ValueError("Expected six similarities per service card")
    diff = sim[:, 0].astype(np.float32) - sim[:, 1].astype(np.float32)
    scale = np.maximum(np.sqrt(np.mean(np.square(diff[:256]), axis=0)), 1e-6)
    _equal(capture["scale"], scale, "northern scale")
    features = (diff[256:] / scale).astype(np.float64)
    weights = np.stack(
        (
            np.full(6, 1 / 6, np.float32),
            capture["slot_router"],
            capture["external_router"],
        )
    )
    if weights.shape != (3, 6) or not np.isfinite(weights).all():
        raise ValueError("Invalid selection weights")
    return np.column_stack([features @ w.astype(np.float64) for w in weights])


def _decide(keys, margin):
    # An observed change on the selected service reverses the target history.
    old, other_eight, preferred_six, preferred = keys[:, :4].astype(int).T
    history = keys[:, 4:].reshape(256, 2, 2)
    change = history[..., 0] != history[..., 1]
    if not (change.sum(1) == 1).all():
        raise ValueError("Expected opposite service histories")
    seven = old[:, None] != change
    use_seven = ((margin > 0) & seven[:, :1]) | ((margin < 0) & seven[:, 1:])
    ambiguous = (other_eight & preferred_six).astype(bool)
    qty = np.where(ambiguous[:, None], 6 + use_seven, 8)
    lane = preferred ^ (preferred_six == 0)
    return np.stack((np.broadcast_to(lane[:, None], qty.shape), qty), axis=-1)


def verify(d, raw, y, h, z):
    if len(raw) != 2:
        raise ValueError("Expected both frozen model captures")
    margin = np.stack([_margins(r, y["sim"][m]) for m, r in enumerate(raw)])
    _equal(h["margin"], margin, "margin")
    np.testing.assert_array_equal(
        np.sign(h["margin"]), np.sign(margin), err_msg="selection sign"
    )
    keys = d["keys"][256:]
    if keys.shape != (256, 8) or not np.isin(keys, (0, 1)).all():
        raise ValueError("Expected binary public evidence")
    _equal(h["action"], np.stack([_decide(keys, v) for v in margin]), "action")
    read = np.take(y["pred"], [0, 2], axis=2)
    _equal(h["read"], read, "read")
    if all("pred" in r for r in raw):
        _equal(y["pred"], np.stack([r["pred"] for r in raw]), "pred")

    retrieved = np.ones((2, 32, 3), bool)
    realized = np.ones((2, 32, 2), bool)
    clear = np.zeros((2, 2), int)
    correct = (read == d["target"][256:, None, :]).all(-1)
    for row in range(256):
        group, position = divmod(row, 8)
        if position < 4:
            clear += correct[:, row]
        else:
            order, query = divmod(position - 4, 2)
            match = order ^ query
            if d["match"][256 + row] != match:
                raise ValueError("Inconsistent service assignment")
            # A zero margin fails retrieval even if fallback quantity six wins.
            retrieved[:, group] &= (1 - 2 * match) * margin[:, row] > 0
            realized[:, group] &= correct[:, row]
    count = retrieved.sum(1)
    retained = (retrieved[:, :, 1:] & realized).sum(1)
    result = {
        "retrieved": retrieved,
        "realized": realized,
        "gain": (count[:, 1:] - count[:, :1]) / 32,
        "retention": np.divide(
            retained, count[:, 1:], out=np.full((2, 2), -1.0), where=count[:, 1:] != 0
        ),
        "clear": clear / 128,
    }
    for name, value in result.items():
        _equal(z[name], value, name)
    return result


def report(*, save=False):
    import rtm_repair_memotopic_data as source
    import rtm_repair_memotopicroute_policy as p

    d = p.io.load(source.DEST, p.PINS[8086])
    raw = [
        p.io.load(source.file(n, name), p.PINS[n])
        for n, name in enumerate(source.MODELS, 8087)
    ]
    y = p.io.load(source.file(8089, "policy"), p.PINS[8089])
    h = p.io.load(p.file(8092, "policy"), p.PINS[8092])
    z = p.io.load(p.file(8093, "score"), p.PINS[8093])
    result = verify(d, raw, y, h, z)
    meta = {
        "run": 8094,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8086, 8087, 8088, 8089, 8092, 8093)],
        "layout": "Reconstruct northern scaling, southern card margins and explicit actions. Count complete provider matches, realized actions and retention conditional on successful selection.",
    }
    if save:
        p.io.save(p.file(8094, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
