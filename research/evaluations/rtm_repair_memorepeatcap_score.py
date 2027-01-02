"""R7534. Maximum achievable by any selection after marginalizing hidden state."""

import numpy as np
import rtm_repair_memorepeatcap_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7534, "score")
LOCK = "8ce0ffacbdd679f5e7a19658f9e918f71a222848b951f0ba884ab298d9d210c5"
COMMIT = "c98552c884500e9640f53de97cc823bdac3b4a20"
DEN = 2 * 20 * 20 * 20 * 2
# A row is the probability mass over a correct replacement, an opposite
# replacement and reuse of the original record, scaled by twenty.
REPEAT = np.array([[20, 0, 0], [18, 2, 0], [9, 1, 10]])


def utilities(v, rates):
    # Axes: reader, repeat quality, error pair, item, display group, observed
    # past, observed probe, action. There is no hidden-world axis left.
    u = np.zeros((3, 3, 5, 32, 8, 2, 2, 3), np.int64)
    for w, i, j in np.ndindex(2, 2, 2):
        a, b = np.rint(rates * 20).astype(int).T
        weight = (a if i != w else 20 - a) * (b if j != w else 20 - b)
        credit = 1 + (1 - 2 * w) * v.astype(np.int64)
        old = credit[..., i, j]
        for k, pair in enumerate(
            (
                (credit[..., w, j], credit[..., 1 - w, j]),
                (credit[..., i, w], credit[..., i, 1 - w]),
                (old, old),
            )
        ):
            mixed = np.einsum("rglm,tm->rtgl", np.stack([*pair, old], -1), REPEAT)
            u[..., i, j, k] += mixed[:, :, None] * weight[None, None, :, None, None]
    return u


def caps(u):
    # Maximize *after* summing out the unobserved rate. Averaging the
    # rate-wise maxima instead would give a different information budget.
    return np.stack(
        [u[..., :limit].max(-1).sum((-1, -2)).mean((2, 3)) / DEN for limit in (2, 3)],
        -1,
    )


def evaluate(z):
    v, g, r = z["votes"], z["pick"], z["rates"]
    if (
        v.shape != (3, 32, 8, 2, 2)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or g.shape != (*v.shape, 6)
        or not np.isin(g, (0, 0.5, 1)).all()
        or not np.array_equal(r, p.prior.RATES)
    ):
        raise ValueError("Invalid repeat experiment")
    u = utilities(v, r)
    pooled = u.mean(2)
    cap = caps(pooled)
    known = np.stack([caps(u[:, :, j]) for j in range(5)]).mean(0)
    shared = caps(pooled[:2] - pooled[2:])
    credit = pooled[..., :1] * g[:, None] + pooled[..., 1:2] * (1 - g[:, None])
    means = np.concatenate([credit, pooled[..., 2:]], -1).sum((4, 5)).mean((2, 3)) / DEN
    gain = cap[:2] - means[2, :, 0][None, :, None]
    if (
        np.any(known + 1e-12 < cap)
        or np.any(cap[..., 0] + 1e-12 < means[..., :6].max(-1))
        or np.any(cap[..., 1] + 1e-12 < means.max(-1))
        or np.any(shared[..., 0] + 1e-12 < means[:2, :, 5] - means[2, :, 0])
    ):
        raise ValueError("Bound violated by an existing policy")
    return {
        "means": means,
        "cap": cap,
        "known": known,
        "shared": shared,
        "gain": gain,
        "excluded": gain < 0.02 - 1e-12,
        "sharedExcluded": shared < 0.02 - 1e-12,
    }


def report():
    if LOCK != PINS[7533]:
        raise ValueError("Changed policies")
    out = evaluate(io.load(p.DEST, LOCK))
    original = io.load(p.prior.file(7531, "score"), PINS[7531])
    np.testing.assert_allclose(out["means"], original["means"], rtol=0, atol=1e-12)
    return {
        "run": 7534,
        "registration": p.REG,
        "sources": [LOCK, PINS[7531]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Reader by repeat reliability by action budget (exactly one, at most one). Known rates are privileged. Gain relative to fixed cosine selection, shared relative to cosine with the same repeat action.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
