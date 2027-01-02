"""R7332. Independent joint decisions, query credit and matched-error audit."""

import numpy as np
import rtm_repair_monitorfit_score as s
from rtm_repair_monitorfit_check import rebuild
from rtm_repair_monitorfit_counts import _counts, reduce_votes
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7332, "verify")


def benefits(delta):
    main = delta[:12]
    ok = (main.mean(1).min(0) >= -0.01 - 1e-12) & (main.mean((0, 1)) >= 0.005 - 1e-12)
    for i in range(8):
        ok &= np.delete(main, i, 1).mean((0, 1)) > 1e-12
    return ok


def direct(a):
    gap = np.empty((14, 8, 2, 5))
    chosen = np.empty((14, 8, 2), int)
    for e, i, m in np.ndindex(14, 8, 2):
        choices = a[e, :, 0, m]
        fit = np.delete(choices, i, axis=0).mean(0)[4:]
        j = int(np.flatnonzero(fit.max() - fit <= 1e-12)[0])
        chosen[e, i, m] = j
        gap[e, i, m] = choices[i, 2] - choices[i, [0, 1, 33, 3, 4 + j]]
    avg = gap[:12].mean((0, 1))
    ok = avg >= 0.01 - 1e-12
    ok[:, 0] &= avg[:, 0] >= 0.03 - 1e-12
    for i in range(8):
        ok &= np.delete(gap[:12], i, 1).mean((0, 1)) > 1e-12
    return {"chosen": chosen, "gap": gap, "internal": ok}


def summary(a, mean):
    x = a[..., 2].swapaxes(2, 3)
    delta = x[..., 0, None] - x[..., [1, 3]]
    mse = []
    for q, e in p.ENV:
        c = _counts(16, e)
        bad = (1 - q) * 2 / 3
        k = _counts(15, bad * (1 - e) + (1 - bad) * e)
        square = (mean[:, :, [0, 1, 2, 3, 4, 7]] - np.array([q, e])) ** 2
        mse.append(np.tensordot(np.outer(c, k), square, axes=2))
    return {"delta": delta, "trust": benefits(delta), "mse": np.stack(mse), **direct(a)}


def check(f):
    data = io.load(p.known.DEST, PINS[7132])
    for i in range(16):
        for b in range(2):
            arg, answer = data["historyExample"][4 * i + i % 2 + 2 * b]
            if (
                p.control(i // 2, b, arg) != answer
                or f["reference"][i, b] != answer
                or f["controlMatch"][i, b] != 1 - 2 * b
            ):
                raise ValueError("Incorrect calibration response")
    need = rebuild(f["q"], f["matches"])
    for k, v in need.items():
        np.testing.assert_allclose(f[k], v, atol=1e-12, rtol=0)
    # Recover peer at e=.2 for all possible trusted counts.
    peers = io.load(p.peer.DEST, PINS[7321])
    new = io.load(p.fresh.DEST, PINS[7327])
    for key in ("q", "matches", "response"):
        np.testing.assert_array_equal(f[key][:7], peers[key])
        np.testing.assert_array_equal(f[key][7], new[key])
    original = np.concatenate([peers["state"], new["state"][None]], 0)
    for j, k in enumerate((0, 1, 2, 3), 3):
        if not (f["state"][..., j] == original[:, None, ..., k]).all():
            raise ValueError("Frozen peer actions changed")
    return need


def report():
    f = io.load(p.DEST, PINS[7330])
    rebuilt = check(f)
    idx, raw = s.panels()
    # Compare common bank on new panel to a separately derived structural grid.
    d = io.load(p.fresh.src.DEST, PINS[7324])
    for j in (0, 1):
        observed = p.peer.base.prior.get_raw(7324, p.fresh.src, j)
        np.testing.assert_array_equal(raw[7, j], p.peer.base.prior.bank(d, observed, 1))
    out = reduce_votes(idx, raw, rebuilt["state"], p.ENV)
    out.update(summary(out["accuracy"], rebuilt["mean"]))
    compare(io.load(s.DEST, PINS[7331]), out)
    same = p.counts(p.ENV[-2:])
    np.testing.assert_allclose(same[0].sum(0), same[1].sum(0), atol=1e-12, rtol=0)
    return {
        "run": 7332,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in sorted({*p.SOURCES, *s.SOURCES, 7325, 7326, 7331})
        ],
        "layout": "Independent convolution and enumeration of calibrated decisions, per-gain comparison, controls, common votes and two equal-mismatch conditions. TV orders: peers, controls.",
    }, {
        "trust": out["trust"],
        "internal": out["internal"],
        "tv": np.array(
            [np.abs(same[0].sum(axis) - same[1].sum(axis)).sum() / 2 for axis in (0, 1)]
        ),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
