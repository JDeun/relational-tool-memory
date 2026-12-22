"""R8079. Verify online evidence, regional actions and paired stream intervals."""

import numpy as np
from rtm_repair_memoquotaaudit_check import check
from rtm_repair_memoquotaaudit_lookup import verify_actions


def _integers(x, name, shape, permitted):
    a = x[name]
    if a.shape != shape or a.dtype.kind not in "iu" or not np.isin(a, permitted).all():
        raise ValueError(f"Invalid {name}")
    return a


def _records(x, z):
    check(x["audit"], x["posterior"], x["shared"], x["choices"])
    n, ticks = x["shared"].shape
    grid = n, ticks, 8
    public = _integers(x, "public", (*grid, 6), (0, 1))
    kind = _integers(z, "kind", (n,), (0, 1))
    state = _integers(z, "state", (n, ticks, 2), (0, 1))
    mode = _integers(z, "mode", grid, (0, 1, 2, 3))
    audit_mode = _integers(z, "auditMode", (n, ticks - 1), (2, 3))
    np.testing.assert_array_equal(state[kind == 0, :, 0], state[kind == 0, :, 1])
    np.testing.assert_array_equal(audit_mode == 3, x["audit"][..., 4])
    np.testing.assert_array_equal(public[..., 4], mode != 0)
    np.testing.assert_array_equal(public[..., 5], mode != 1)
    transport = public[..., 0]
    # Each transport contributes one of each obvious mode and two ambiguous rows.
    for t in range(2):
        for category, count in enumerate((1, 1, 2)):
            selected = (transport == t) & (np.minimum(mode, 2) == category)
            if not (selected.sum(-1) == count).all():
                raise ValueError("Incorrect block composition")
    changed = np.take_along_axis(
        state[:, 1:] != state[:, :-1], transport[:, 1:], axis=2
    )
    return kind, changed, mode, public[..., 1]


def _grade(actions, mode, preferred):
    if actions.shape != (*mode.shape, 6, 3, 2) or actions.dtype.kind not in "iu":
        raise ValueError("Invalid actions")
    lane, amount = actions[..., 0], actions[..., 1]
    if not np.isin(lane, (0, 1)).all() or not np.isin(amount, np.arange(1, 9)).all():
        raise ValueError("Unconstrained action")
    # Lane limits by mode, ordered preferred then alternate.
    limits = np.array([[8, 4], [4, 8], [6, 8], [7, 8]])[mode]
    other = lane != preferred[..., None, None]
    approved = amount <= np.where(
        other, limits[..., 1, None, None], limits[..., 0, None, None]
    )
    optimum = np.maximum(limits[..., 0], limits[..., 1] - 3)
    correct = approved & (amount.astype(int) - 3 * other == optimum[..., None, None])
    return correct, approved


def _paired(correct):
    per_stream = correct.mean((1, 2))
    baseline = per_stream[:, 5, :2]
    alternatives = [per_stream[:, i, :2] for i in (0, 1, 2)]
    alternatives.extend(per_stream[:, i, 2, None] for i in (5, 4))
    differences = np.stack([baseline - values for values in alternatives], axis=-1)
    n = len(correct)
    draws = np.random.default_rng(807702).integers(n, size=(4096, n))
    # Count multiplicities to resample complete streams, never rows within a stream.
    freq = np.zeros((4096, n), int)
    np.add.at(freq, (np.arange(4096)[:, None], draws), 1)
    samples = np.einsum("bn,nmk->bmk", freq, differences) / n
    interval = np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=0), 0, -1)
    delta = differences.mean(0)
    clear = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "differences": differences,
        "delta": delta,
        "interval": interval,
        "pass": clear[:, :2].all(1) & (delta[:, 2] >= 0),
        "internal": clear[:, 3:].all(1),
    }


def verify(x, z):
    kind, changed, mode, preferred = _records(x, z)
    correct, approved = _grade(x["actions"], mode, preferred)
    result = {
        "correct": correct,
        "approved": approved,
        "accuracy": correct.mean((0, 1, 2)),
        "approval": approved.mean((0, 1, 2)),
        "byKind": np.stack([correct[kind == k].mean((0, 1, 2)) for k in (0, 1)]),
        "byChange": np.stack(
            [correct[:, 1:][changed == flag].mean(0) for flag in (False, True)]
        ),
        "usage": np.stack(
            [(x["choices"] == a).mean((0, 1, 2)) for a in (-1, 0, 1)], axis=1
        ),
        **_paired(correct),
    }
    for name, value in result.items():
        saved = z[name]
        if saved.shape != value.shape or saved.dtype.kind != value.dtype.kind:
            raise ValueError(f"Invalid {name} dimensions or type")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                saved, value, rtol=0, atol=1e-12, equal_nan=False, err_msg=name
            )
        else:
            np.testing.assert_array_equal(saved, value, err_msg=name)
    return result


def report(*, save=False):
    import rtm_repair_memoquotaaudit_policy as p

    d = p.io.load(p.base.DEST, p.PINS[8062])
    y = p.io.load(p.base.file(8065, "policy"), p.PINS[8065])
    x = p.io.load(p.DEST, p.PINS[8077])
    verify_actions(d, y, x["public"], x["choices"], x["actions"])
    z = p.io.load(p.file(8078, "score"), p.PINS[8078])
    result = verify(x, z)
    meta = {
        "run": 8079,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8062, 8065, 8077, 8078)],
        "layout": "Audit pre-block forecasts, frozen action lookup, permissions, maximum utility and decisions by regime. Resample paired streams by multiplicity for the 95% intervals and both gates.",
    }
    if save:
        p.io.save(p.file(8079, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
