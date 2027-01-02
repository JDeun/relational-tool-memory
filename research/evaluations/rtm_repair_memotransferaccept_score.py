"""R7973. Noisy rechecks with acceptance pinned before seeing the answer."""

import numpy as np
import rtm_repair_memotransferaccept_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS, src = p.io, p.PINS, p.src
LOCK = "af6c54ab2e146f167460cad8c9383ee7a4cbb00344531c290e7364919f0edb90"
COMMIT = "5810142649a58b0fc8b1aa1aab0384c785b9bb95"
DEST = p.file(7973, "score")
ERROR = np.array([0, 0.10, 0.25, 0.45])
DIRECT = (1, 2, 5, 6, 7, 8)


def _check(x, b, a):
    t = a["tickets"]
    if (
        t.shape != (2, 169, 13, 64, 2, 2, 2, 7, 2)
        or t.dtype != np.int8
        or t.min() < 0
        or t.max() > 2
        or (t[..., 0] + t[..., 1] > 2).any()
    ):
        raise ValueError("Invalid acceptance tickets")
    c = x["choice"]
    if (
        c.shape != (2, 169, 64, 2, 2, 2, 6)
        or c.dtype.kind not in "iu"
        or c.min() < 0
        or c.max() > 2
    ):
        raise ValueError("Invalid source allocation")
    v = x["vote"]
    fresh = b["returns"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    if (
        fresh.shape != (64, 2, 2)
        or fresh.dtype.kind not in "iu"
        or b["groups"].shape != (2, 16, 5, 17, 7)
    ):
        raise ValueError("Invalid exact recheck reference")
    np.testing.assert_array_equal(x["rates"], RATES)
    np.testing.assert_array_equal(a["error"], ERROR)
    i, j = np.indices((13, 13)).reshape(2, -1)
    np.testing.assert_array_equal(
        x["profile"], np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    )
    for slot, audit in enumerate((i, j)):
        selected = c[:, :, None, ..., 0]
        direct = c[:, :, None, ..., 4]
        if slot:
            selected, direct = 2 - selected, 2 - direct
        active = (audit[:, None] > np.arange(13))[None, :, :, None, None, None, None]
        if (t[..., 1, slot] != selected).any() or t[..., 2, slot].any():
            raise ValueError("Always/never acceptance controls changed")
        if (t[..., 3, slot] != selected * active).any() or (
            t[..., 6, slot] != direct * active
        ).any():
            raise ValueError("Audit controls changed")
        for policy, budget in ((0, selected), (4, selected), (5, direct)):
            accepted = t[..., policy, slot]
            if ((accepted > 0) & (accepted != budget)).any():
                raise ValueError("Acceptance altered an assigned ticket count")
        if (t[..., 4, slot] * direct != t[..., 5, slot] * selected).any():
            raise ValueError("Ridge acceptance changed between allocations")
    # A collision between the two implementations at an input cannot reveal
    # which version supplied its answer. Check both original time orders.
    same = fresh[..., 0] == fresh[..., 1]
    for order in range(2):
        for data in (v, t.reshape(2, -1, 64, 2, 2, 2, 7, 2)):
            r = data[:, :, :, order]
            for slot in (0, 1):
                collide = r[:, :, same[:, order ^ slot]]
                if not np.array_equal(
                    collide.take(0, axis=3 + slot), collide.take(1, axis=3 + slot)
                ):
                    raise ValueError("A collision changed a decision")
    return i, j


def _routes(x, b, a):
    i, j = _check(x, b, a)
    pair = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    third = law(12, ERROR)
    # Integrate the joint mass of (profile,accepted slot) conditional
    # on both original observations. No current truth enters this table.
    accepted = np.empty((2, 3, 5, 4, 64, 2, 2, 2, 7, 2))
    weights = np.empty((5, 3))
    for profile in range(3):
        use = x["profile"] == profile
        weights[:, profile] = pair[use].sum(0)
        mass = np.einsum("ar,ku->ruak", pair[use], third).reshape(20, -1)
        for m in (0, 1):
            rows = a["tickets"][m, use].reshape(mass.shape[1], -1)
            pooled = mass @ rows.astype(float)
            accepted[m, profile] = pooled.reshape(5, 4, 64, 2, 2, 2, 7, 2) / 2
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12, rtol=0)
    return weights, accepted


def outcomes(x, b, a):
    weights, accepted = _routes(x, b, a)
    votes = x["vote"].astype(float)
    e, f = RATES.T
    q = ERROR[None, None, :, None, None, None, None]
    out = np.zeros((2, 5, 4, 64, 2, 17, 7))
    rate = np.zeros((2, 5, 4, 7))
    for h, r in np.ndindex(2, 2):
        before = votes[..., h, r, :]
        base = np.einsum("up,mptod->mutod", weights, before)
        action = accepted[..., h, r, :, :]
        # Rejected tickets and unchanged versions both keep their previous
        # vote. Only the accepted mass can flip a version, in its own slot.
        old = np.einsum(
            "mpuqtos,mptod->muqtods", action[..., 0], votes[..., 1 - h, r, :] - before
        )
        recent = np.einsum(
            "mpuqtos,mptod->muqtods", action[..., 1], votes[..., h, 1 - r, :] - before
        )
        frequency = action.sum((1, -1)).mean((3, 4))
        for truth in (0, 1):
            mass = (e if h != truth else 1 - e) * (f if r != truth else 1 - f) / 2
            score = (
                base[:, :, None, ..., None]
                + old * (q if h == truth else 1 - q)
                + recent * (q if r == truth else 1 - q)
            )
            out += (
                mass[None, :, None, None, None, None, None]
                * (1 + (1 - 2 * truth) * score)
                / 2
            )
            rate += mass[None, :, None, None] * frequency
    groups = (
        out.reshape(2, 5, 4, 16, 4, 2, 17, 7).mean((4, 5)).transpose(0, 3, 1, 2, 4, 5)
    )
    np.testing.assert_allclose(
        groups[:, :, :, 0, :, 1], b["groups"][..., 0], atol=1e-12, rtol=0
    )
    for error in range(4):
        np.testing.assert_allclose(
            groups[:, :, :, error, :, 2], b["groups"][..., 6], atol=1e-12, rtol=0
        )
    np.testing.assert_allclose(rate[..., 1], 1, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(rate[..., 2], 0)
    return groups, rate


def evaluate(x, b, a):
    g, acceptance = outcomes(x, b, a)
    avg = g.mean((2, 3))
    by_error = g.mean((1, 2))
    guard = by_error[:, -1, 0, 0] - by_error[:, -1, 0, 2]
    primary = avg[..., 0, :1]
    gain = primary - avg[..., 0, 1:5]
    lead = primary - np.concatenate((avg[..., DIRECT, 0], avg[..., 8, 5:7]), -1)
    adj = adjusted(gain)
    against = adjusted(lead)
    keep = (
        (gain.mean(1) >= 0.005 - 1e-12).all(1)
        & (adj <= 0.05).all(1)
        & (guard >= -0.01 - 1e-12)
    )
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (against <= 0.05).all(1)
    return {
        "groups": g,
        "summary": avg.mean(1),
        "byError": by_error,
        "acceptance": acceptance,
        "gain": gain.mean(1),
        "adjusted": adj,
        "guard": guard,
        "keep": keep,
        "lead": lead.mean(1),
        "againstDirect": against,
        "directPass": direct,
        "superior": keep & direct,
    }


def report():
    if PINS[7972] != LOCK:
        raise ValueError("Changed acceptance policy")
    sources = (7969, 7970, 7972)
    paths = (src.file(7969, "policy"), src.file(7970, "score"), p.DEST)
    y = evaluate(
        *(io.load(path, PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    return {
        "run": 7973,
        "registration": p.REG,
        "sources": [PINS[n] for n in sources],
        "freeze": LOCK,
        "commit": COMMIT,
        "policies": p.NAMES,
        "rates": RATES.tolist(),
        "error": ERROR.tolist(),
        "layout": "Model, family, original rate pair, check error, R7969 reader and acceptance rule. Acceptance indexed by model, original pair, check error and rule. Guard compares the internal rule to rejection at 45 percent. Lead compares six readers using rule zero, then ridge at rules five and six. Returns replayed from R7970.",
    }, y


if __name__ == "__main__":
    io.save(DEST, *report())
