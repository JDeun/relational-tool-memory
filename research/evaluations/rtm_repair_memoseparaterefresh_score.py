"""R7961. Refresh trust after a single noisy recheck without rerouting it."""

import numpy as np
import rtm_repair_memoseparaterefresh_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = p.io, p.PINS
LOCK = "566ae0cc81a62220dbec51702b1cc12cf459e0bd36efc8a7dc5d792823620b26"
COMMIT = "1dabe36b3b6dd0791a4dc12d8c28a00eb62a996e"
DEST = p.file(7961, "score")
ERROR = np.array([0, 0.10, 0.25, 0.45])


def _routes(z, x, a):
    i, j = np.indices((13, 13)).reshape(2, -1)
    k = np.arange(13)
    use = np.maximum(i, j)[:, None] > k
    before = a["before"]
    after = a["after"]
    np.testing.assert_array_equal(a["use"], use)
    np.testing.assert_array_equal(x["use"], use)
    np.testing.assert_array_equal(x["profile"], before)
    np.testing.assert_array_equal(x["rates"], RATES)
    np.testing.assert_array_equal(z["rates"], RATES)
    np.testing.assert_array_equal(x["error"], ERROR)
    np.testing.assert_array_equal(before, 1 + np.sign(j - i) * (abs(j - i) > 1))
    delta = np.stack([j[:, None] - k, k - i[:, None]], -1)
    np.testing.assert_array_equal(after, 1 + np.sign(delta) * (abs(delta) > 1))
    c = x["choice"]
    if (
        c.shape != (2, 169, 13, 64, 2, 2, 2, 4)
        or c.dtype.kind not in "iu"
        or c.min() < 0
        or c.max() > 2
    ):
        raise ValueError("Invalid allocation")
    np.testing.assert_array_equal(c[:, ~use], 1)

    pair = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    mass = np.einsum("ar,ku->akru", pair, law(12, ERROR))
    mix = pair.T @ (before[:, None] == np.arange(3))
    np.testing.assert_allclose(z["mix"], mix, atol=1e-12, rtol=0)
    calls = mass[use].sum(0)
    skipped = np.stack([mass[~use & (before[:, None] == t)].sum(0) for t in range(3)])
    # Pool the original ticket decisions by the profile *after* each possible
    # choice. Neither the replacement value nor its accuracy affects the tickets.
    routes = np.zeros((2, 2, 3, 5, 4, 64, 2, 2, 2, 5))
    for slot, profile in np.ndindex(2, 3):
        mask = use & (after[..., slot] == profile)
        weights = mass[mask].reshape(-1, 20)
        tickets = c[:, mask].transpose(1, 0, 2, 3, 4, 5, 6).reshape(len(weights), -1)
        if slot == 1:
            tickets = 2 - tickets
        pooled = (weights.T @ tickets.astype(float)) / 2
        target = routes[slot, :, profile]
        target[..., :4] = pooled.reshape(5, 4, 2, 64, 2, 2, 2, 4).transpose(
            2, 0, 1, 3, 4, 5, 6, 7
        )
        target[..., 4] = weights.sum(0).reshape(5, 4, 1, 1, 1, 1) / 2
    np.testing.assert_allclose(skipped.sum(0) + calls, 1, atol=1e-12, rtol=0)
    return mix, skipped, calls, routes


def outcomes(z, x, a):
    v = z["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    mix, skipped, calls, routes = _routes(z, x, a)
    e, f = RATES.T
    out = np.zeros((2, 5, 4, 64, 2, 17, 6))
    for h, b in np.ndindex(2, 2):
        original = v[..., h, b, :]
        skip = np.einsum("rp,mptod->mrtod", mix, original)
        unused = np.einsum("pru,mptod->mrutod", skipped, original)
        # votes[..., r] integrates both possible slots if the new return
        # corresponds to implementation r, even when it repeats the old value.
        votes = [
            np.einsum(
                "mprutos,mptod->mrutods", routes[0, ..., h, b, :], v[..., r, b, :]
            )
            + np.einsum(
                "mprutos,mptod->mrutods", routes[1, ..., h, b, :], v[..., h, r, :]
            )
            for r in (0, 1)
        ]
        for truth in (0, 1):
            weight = (e if h != truth else 1 - e) * (f if b != truth else 1 - f) / 2
            q = ERROR[None, None, :, None, None, None, None]
            score = unused[..., None] + (1 - q) * votes[truth] + q * votes[1 - truth]
            sign = 1 - 2 * truth
            out[..., :5] += (
                weight[None, :, None, None, None, None, None] * (1 + sign * score) / 2
            )
            out[..., 5] += (
                weight[None, :, None, None, None, None]
                * (1 + sign * skip[:, :, None])
                / 2
            )
    groups = (
        out.reshape(2, 5, 4, 16, 4, 2, 17, 6).mean((4, 5)).transpose(0, 3, 1, 2, 4, 5)
    )
    return groups, calls


def evaluate(z, x, b, a):
    g, calls = outcomes(z, x, a)
    fixed = b["groups"]
    np.testing.assert_allclose(calls, b["calls"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(g[..., 5], fixed[..., 5], atol=1e-12, rtol=0)
    avg = g.mean((2, 3))
    by_error = g.mean((1, 2))
    guard = by_error[:, -1, 0, 0] - by_error[:, -1, 0, 5]
    primary = avg[..., 0, :1]
    update = primary - fixed[..., 0, :1].mean((2, 3))
    gain = primary - avg[..., 0, 1:5]
    lead = primary - np.concatenate(
        (avg[..., [1, 2, 6, 8], 0], avg[..., 8, 3:4]), axis=-1
    )
    af, ag, ad = adjusted(update), adjusted(gain), adjusted(lead)
    refresh = (
        (update.mean(1)[:, 0] >= 0.005 - 1e-12)
        & (af[:, 0] <= 0.05)
        & (guard >= -0.01 - 1e-12)
    )
    keep = (gain.mean(1) >= 0.005 - 1e-12).all(1) & (ag <= 0.05).all(1)
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (ad <= 0.05).all(1)
    summary = avg.mean(1)
    return {
        "groups": g,
        "summary": summary,
        "overall": g.mean(1),
        "byError": by_error,
        "calls": calls,
        "guard": guard,
        "vsNone": summary[..., :5] - summary[..., 5:6],
        "update": update.mean(1),
        "againstFixed": af,
        "refreshPass": refresh,
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "adjusted": ag,
        "againstDirect": ad,
        "keep": keep,
        "directPass": direct,
        "superior": refresh & keep & direct,
    }


def report():
    if PINS[7960] != LOCK:
        raise ValueError("Changed refresh policy")
    sources = (7948, 7954, 7955, 7960)
    paths = (
        p.src.file(7948, "policy"),
        p.parent.DEST,
        p.parent.file(7955, "score"),
        p.DEST,
    )
    y = evaluate(
        *(io.load(path, PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    return {
        "run": 7961,
        "registration": p.REG,
        "sources": [PINS[n] for n in sources],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": RATES.tolist(),
        "error": ERROR.tolist(),
        "policies": (*p.NAMES, "skip"),
        "layout": "Model, family, original rate pair, check error, R7948 reader, allocation. Update compares the primary with R7955. Refresh requires the 45 percent guard. Keep tests allocation separately. Direct includes ridge using allocation 3.",
    }, y


if __name__ == "__main__":
    io.save(DEST, *report())
