"""R7955. Compare four equal-call policies under noisy in-place rechecks."""

import numpy as np
import rtm_repair_memoseparatecheck_score as check
import rtm_repair_memoseparaterisk_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS, src = p.io, p.PINS, p.src
LOCK = "9aed404d4c1d11fa6b43b84e25267fb79dc261842b27700ab532320a5ed179f9"
COMMIT = "422db273d9ddc0e99b4907160f39b7847e4fbe70"
DEST = p.file(7955, "score")
ERROR = np.array([0, 0.10, 0.25, 0.45])
DIRECT = (1, 2, 6, 8)


def _routes(prior, x):
    choice = x["choice"]
    if (
        choice.shape != (2, 169, 13, 64, 2, 2, 2, 4)
        or choice.dtype.kind not in "iu"
        or choice.min() < 0
        or choice.max() > 2
    ):
        raise ValueError("Invalid allocation")
    i, j = np.indices((13, 13)).reshape(2, -1)
    use = np.maximum(i, j)[:, None] > np.arange(13)
    np.testing.assert_array_equal(x["use"], use)
    np.testing.assert_array_equal(choice[:, ~use], 1)
    np.testing.assert_array_equal(x["profile"], prior["profile"])
    np.testing.assert_array_equal(x["rates"], RATES)
    np.testing.assert_array_equal(x["error"], ERROR)
    weights, original = check._routes(prior)
    pair = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    third = law(12, ERROR)
    # Integrate only histories where the check is permitted. Matrix rows
    # group the 20 rate pairs by input profile before weighting the tickets.
    past = np.zeros((2, 3, 5, 4, 64, 2, 2, 2, 6))
    calls = np.zeros((3, 5, 4, 6))
    for profile in range(3):
        a, k = np.nonzero(use & (x["profile"][:, None] == profile))
        mass = np.einsum("ar,au->rua", pair[a], third[k])
        calls[profile, :, :, :4] = mass.sum(2)[..., None]
        block = choice[:, a, k].swapaxes(0, 1).reshape(len(a), -1)
        pooled = mass.reshape(20, -1) @ block.astype(float)
        past[:, profile, ..., :4] = (
            pooled.reshape(5, 4, 2, 64, 2, 2, 2, 4).transpose(2, 0, 1, 3, 4, 5, 6, 7)
            / 2
        )
    # Policies four and five respectively always check with R7951's
    # original impact rule, or never call the recheck source.
    past[..., 4] = original[:, :, :, None, ..., 0]
    calls[..., 4] = weights.T[:, :, None]
    recent = calls[None, :, :, :, None, None, None, None, :] - past
    if min(past.min(), recent.min()) < -1e-12:
        raise ArithmeticError("Invalid recheck mass")
    return weights, past, recent, calls[..., 0].sum(0)


def outcomes(z, prior, x):
    v = z["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    weights, past, recent, calls = _routes(prior, x)
    np.testing.assert_array_equal(z["rates"], RATES)
    np.testing.assert_allclose(z["mix"], weights, rtol=0, atol=1e-12)
    # A replacement changes an observed implementation label iff it
    # differs from that label. Score this flip at its original position.
    e, f = RATES.T
    out = np.zeros((2, 5, 4, 64, 2, 17, 6))
    for h, b in np.ndindex(2, 2):
        before = v[..., h, b, :]
        unchanged = np.einsum("rp,mptok->mrtok", weights, before)
        old = np.einsum(
            "mprutos,mptok->mrutoks", past[..., h, b, :], v[..., 1 - h, b, :] - before
        )
        new = np.einsum(
            "mprutos,mptok->mrutoks", recent[..., h, b, :], v[..., h, 1 - b, :] - before
        )
        for truth in (0, 1):
            mass = (e if h != truth else 1 - e) * (f if b != truth else 1 - f) / 2
            q = ERROR[None, None, :, None, None, None, None]
            score = (
                unchanged[:, :, None, ..., None]
                + old * (q if h == truth else 1 - q)
                + new * (q if b == truth else 1 - q)
            )
            out += (
                mass[None, :, None, None, None, None, None]
                * (1 + (1 - 2 * truth) * score)
                / 2
            )
    groups = (
        out.reshape(2, 5, 4, 16, 4, 2, 17, 6).mean((4, 5)).transpose(0, 3, 1, 2, 4, 5)
    )
    return groups, calls


def evaluate(z, prior, x):
    g, calls = outcomes(z, prior, x)
    avg = g.mean((2, 3))
    by_error = g.mean((1, 2))
    guard = by_error[:, -1, 0, 0] - by_error[:, -1, 0, 5]
    primary = avg[..., 0, 0:1]
    gain = primary - avg[..., 0, 1:4]
    lead = primary - np.concatenate((avg[..., DIRECT, 0], avg[..., 8, 3:4]), axis=-1)
    a, b = adjusted(gain), adjusted(lead)
    keep = (
        (gain.mean(1) >= 0.005 - 1e-12).all(1)
        & (a <= 0.05).all(1)
        & (guard >= -0.01 - 1e-12)
    )
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (b <= 0.05).all(1)
    summary = avg.mean(1)
    return {
        "groups": g,
        "summary": summary,
        "overall": g.mean(1),
        "byError": by_error,
        "calls": calls,
        "guard": guard,
        "vsNone": summary[..., :5] - summary[..., 5:6],
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "directPass": direct,
        "superior": keep & direct,
    }


def report():
    if PINS[7954] != LOCK:
        raise ValueError("Changed check allocation")
    d = io.load(src.DEST, PINS[7945])
    z = io.load(src.file(7948, "policy"), PINS[7948])
    prior = io.load(p.parent.file(7951, "policy"), PINS[7951])
    saved = io.load(p.parent.file(7952, "score"), PINS[7952])
    x = io.load(p.file(7954, "policy"), LOCK)
    fresh = saved["returns"]
    if fresh.shape != (64, 2, 2) or fresh.dtype.kind not in "iu":
        raise ValueError("Invalid saved returns")
    np.testing.assert_array_equal(fresh, d["runs"][:, :2, 1:].astype(np.int64))
    check._collisions(d, z["vote"])
    check._collisions(d, prior["choice"])
    check._collisions(d, x["choice"].reshape(2, 169 * 13, 64, 2, 2, 2, 4))
    y = evaluate(z, prior, x)
    np.testing.assert_allclose(
        y["groups"][:, :, :, 0, :, 4], saved["groups"][..., 0], atol=1e-12, rtol=0
    )
    for u in range(4):
        np.testing.assert_allclose(
            y["groups"][:, :, :, u, :, 5], saved["groups"][..., 5], atol=1e-12, rtol=0
        )
    return {
        "run": 7955,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7945, 7948, 7951, 7952, 7954)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": check.METHODS,
        "rates": RATES.tolist(),
        "error": ERROR.tolist(),
        "policies": (*p.NAMES, "always prior", "skip"),
        "layout": "Model, family, original pair, recheck error, reader and allocation. Calls apply to the first four policies. Last control in lead uses ridge with policy 3. Guard measures primary versus skip at 45 percent. Returns retained from R7952.",
    }, {**y, "returns": fresh}


if __name__ == "__main__":
    io.save(DEST, *report())
