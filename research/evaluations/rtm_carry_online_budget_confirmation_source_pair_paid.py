"""R5688. Test frozen per-pair predictions at matched evidence budgets."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_evidence as sweep

source, check, old = sweep.source, sweep.check, sweep.old
base, cost = old.base, old.cost
REG = "436d0825a05037d91586c585d1b95b9ac696a909"
LOCK = "0222844d02e91582b8729aabcab8fe64943ef16d29f2e28eef2eb82c51e51dac"
DEST = check.ROOT / "rtm-autoresearch-5688-confirmation-source-pair_paid.json"
RAW = DEST.with_suffix(".npz")
GATES = ("meets", "improves", "close", "unique")
PRIMARY = (2, 2)


def forecast(n, k, m):
    if m not in sweep.EXTRA or not ((0 <= k) & (k <= n)).all():
        raise ValueError("Unexpected support")
    total = 12 + m

    def logrise(x):
        z = x[..., None] + np.arange(total + 1)
        z[..., 0] = 1.0
        return np.cumsum(np.log(z), axis=-1)

    a, b = logrise(k), logrise(n - k)
    h = np.arange(9)[:, None] + np.arange(5 + m)

    def support(x, y):
        v = x[..., h] + y[..., total - h]
        return np.logaddexp(np.log(0.8) + v, np.log(0.2) + v[..., ::-1, :])

    return np.exp(-np.logaddexp(0.0, support(b, a) - support(a, b)))


def integrate(p, y, w, m):
    n = p.shape[1] - 1
    if (
        p.shape != (11, n + 1, 32)
        or y.shape != (32,)
        or w.shape != (2, n + 1, 9, 5 + m)
    ):
        raise ValueError("Invalid observations")
    pred = forecast(n, n * p, m)
    truth = y[None, None, :, None, None]
    before = (pred - truth) ** 2
    opened, p0, p1 = cost._decision(pred, np.asarray(cost.PRICES))
    signal = cost.FLIP + (1 - 2 * cost.FLIP) * truth
    checked = (1 - signal) * (p0 - truth) ** 2 + signal * (p1 - truth) ** 2
    after = np.where(opened, checked[..., None], before[..., None])

    def mean(x):
        return np.einsum("rijk,aijkp->rap", w, x.mean(2), optimize=True)

    early, act, end = (
        mean(np.broadcast_to(before[..., None], after.shape)),
        mean(opened),
        mean(after),
    )
    return np.stack((early, act, end, end + act * cost.PRICES), axis=-1)


def score(pair, y):
    rows = []
    for n in old.SIZES:
        hits = np.arange(n + 1)[:, None]
        ones = np.where(y, hits, n - hits)
        inputs = np.concatenate(
            (
                base.old.pool(pair, ones, n),
                np.broadcast_to(ones / n, (3, 1, n + 1, 32)),
            ),
            axis=1,
        )
        sizes = []
        for m in sweep.EXTRA:
            # Conditional on y=1, the vote count equals the number of
            # correct reports. By label symmetry both classes have this hit law.
            joint = sweep.populations(n, m)
            w = (2 * joint[..., 1]).reshape(2, n + 1, 9, 5 + m)
            np.testing.assert_allclose(w.sum((1, 2, 3)), 1.0, rtol=0, atol=1e-12)
            sizes.append(np.stack([integrate(p, y, w, m) for p in inputs]))
        rows.append(np.stack(sizes, 1))
    return np.stack(rows, 2)


def summarize(s, prices, caps, lower):
    if s.shape != (3, 5, 3, 2, 11, 2, 4) or not np.isfinite(s).all():
        raise ValueError("Incomplete cost array")
    np.testing.assert_allclose(
        s[..., 3], s[..., 2] + s[..., 1] * cost.PRICES, rtol=0, atol=1e-12
    )
    mean = s[..., 3].mean((2, 5))
    gap = 0.8 * mean[:, :, 0] + 0.2 * mean[:, :, 1] - lower[None, :, None]
    if (gap < -1e-12).any():
        raise ArithmeticError("Below attainable information bound")
    paid = mean[:, None] + prices[None, :, :, None, None]
    avg = paid.mean(3)
    hidden = avg[..., 0]
    gain = hidden[:, :, :1] - hidden
    comp = avg[..., [base.ARMS.index(k) for k in base.CONTROLS]] - hidden[..., None]
    primary = paid[..., 0]
    meets = (np.concatenate((primary, hidden[..., None]), axis=-1) <= caps).all(-1)
    flags = np.stack(
        (meets, gain >= 0.001, np.abs(comp[..., 0]) <= 0.001, (comp >= 0.0001).all(-1)),
        -1,
    )
    doc = {
        "hidden": primary.tolist(),
        "gain": gain.tolist(),
        "advantage": comp.tolist(),
        "flags": flags.tolist(),
        "allFlags": flags.all(0).tolist(),
        "minBoundGap": float(gap.min()),
        "primary": flags[:, PRIMARY[0], PRIMARY[1]].tolist(),
    }
    return doc, {"scores": s, "paid": paid, "flags": flags, "boundGap": gap}


def report():
    for path, sha in (
        (sweep.DEST, LOCK),
        (sweep.last.DEST, sweep.LOCK),
        (old.DEST, sweep.last.LOCK),
        (base.old.DEST, base.LOCK),
    ):
        source.prev.verify(path, sha)
    with np.load(sweep.RAW) as f:
        prices, caps, lower = f["price"], f["caps"], f["lower"][:, 80]
        np.testing.assert_allclose(
            prices,
            0.015 * np.array(sweep.EXTRA)[None, :] / np.array(sweep.LENGTH)[:, None],
            rtol=0,
            atol=1e-14,
        )
    cases, y, _ = base.old.inputs()
    raw = {"cases": cases, "prices": prices, "caps": caps, "lower": lower}
    doc = {
        "run": 5688,
        "registration": REG,
        "source": LOCK,
        "prior": 0.8,
        "sizes": old.SIZES,
        "rates": old.RATES,
        "arms": base.ARMS,
        "controls": base.CONTROLS,
        "gates": GATES,
        "seeds": base.old.old.live.fusion.SEEDS,
        "names": base.old.NAMES,
        "fields": cost.FIELDS,
        "extra": sweep.EXTRA,
        "length": sweep.LENGTH,
        "prices": cost.PRICES,
        "caps": caps.tolist(),
        "candidate": {"length": 16, "extra": 2},
        "axes": {
            "scores": "seed extra size regime arm currentPrice field before extra charge",
            "paid": "seed length extra regime arm",
            "flags": "seed length extra gate",
            "hidden": "seed length extra regime",
            "gain": "seed length extra",
            "advantage": "seed length extra control",
            "boundGap": "seed extra arm",
            "primary": "seed gate",
        },
    }
    with np.load(base.old.RAW) as g, np.load(old.RAW) as ref:
        for name in base.old.NAMES:
            s = score(g[name + "_pair"], y)
            original = ref["independent_" + name + "_scores"][
                :, :, :2, :, :, 3, :, :
            ].mean(3)
            np.testing.assert_allclose(s[:, 0], original, rtol=0, atol=1e-12)
            doc[name], arrays = summarize(s, prices, caps, lower)
            raw.update({name + "_" + k: x for k, x in arrays.items()})
            print(name, flush=True)
    np.testing.assert_array_equal(raw["qwen_paid"][..., -1], raw["gemma_paid"][..., -1])
    doc["jointFlags"] = (
        np.stack([raw[name + "_flags"] for name in base.old.NAMES]).all((0, 1)).tolist()
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "prior",
            "sizes",
            "rates",
            "arms",
            "controls",
            "gates",
            "seeds",
            "names",
            "fields",
            "extra",
            "length",
            "prices",
            "caps",
        ),
    )
