"""R5684. Transfer the fixed 4:1 prior without supplying a reliability grid."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_bound as bound

base, source, check = bound.old, bound.source, bound.check
beta, cost = base.beta, base.cost
REG = "53ef13971b6807ec17dca44708e7ac035ad9c0a3"
LOCK = "c1ed6a1cc24f19d331c1f25d8097d62edb28ecc637cd8d1ff2165aab9331ba45"
DEST = check.ROOT / "rtm-autoresearch-5684-confirmation-source-pair_prior.json"
RAW = DEST.with_suffix(".npz")
SIZES = (1, 4, 6, 7, 10)
RATES = (0.06, 0.22, 0.39, 0.47, 0.53, 0.61, 0.78, 0.94)
REGIMES = (*base.REGIMES, "unrelated")
MODES = (*beta.MODES, "weighted")
PANELS = ("original", "fresh")


def likelihood(n, k):
    # Cancel factors common to both labels and orientations. Use
    # unnormalized likelihoods, not an average of normalized predictions.
    if n <= 0 or not ((0 <= k) & (k <= n)).all():
        raise ValueError("Bad vote count")
    a = beta._log_rising(k.reshape(-1)).reshape(*k.shape, 13)
    b = beta._log_rising((n - k).reshape(-1)).reshape(*k.shape, 13)
    h = np.arange(9)[:, None] + np.arange(5)
    return a[..., h] + b[..., 12 - h], b[..., h] + a[..., 12 - h]


def mix(yes, no, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("Bad prior")

    def combine(log_mass):
        if alpha == 1:
            return log_mass
        if alpha == 0:
            return log_mass[..., ::-1, :]
        return np.logaddexp(
            np.log(alpha) + log_mass, np.log1p(-alpha) + log_mass[..., ::-1, :]
        )

    return np.exp(-np.logaddexp(0.0, combine(no) - combine(yes)))


def law(n, rates, regimes):
    x = np.stack(
        [
            np.einsum(
                "i,j,k->ijk",
                base.mass(n, q),
                base.mass(8, {"stay": q, "reverse": 1 - q, "unrelated": 0.5}[regime]),
                base.mass(4, q),
            )
            for regime in regimes
            for q in rates
        ]
    )
    np.testing.assert_allclose(x.sum((1, 2, 3)), 1, rtol=0, atol=1e-12)
    return x.reshape(len(regimes), len(rates), n + 1, 9, 5)


def evaluate(p, y, w):
    n = p.shape[1] - 1
    if (
        p.shape != (11, n + 1, 32)
        or w.shape[-3:] != (n + 1, 9, 5)
        or y.shape != (32,)
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Missing cases")
    k = n * p
    ref = beta.predict(n, k[..., None, None], np.arange(9)[:, None], np.arange(5))
    yes, no = likelihood(n, k)
    np.testing.assert_allclose(mix(yes, no, 0.5), ref[..., 2], rtol=0, atol=1e-13)
    pred = np.concatenate((ref, mix(yes, no, 0.8)[..., None]), axis=-1)
    truth = y[None, None, :, None, None, None]
    pre = (pred - truth) ** 2
    act, a, b = cost._decision(pred, np.array(cost.PRICES))
    signal = cost.FLIP + (1 - 2 * cost.FLIP) * truth
    checked = (1 - signal) * (a - truth) ** 2 + signal * (b - truth) ** 2
    post = np.where(act, checked[..., None], pre[..., None])

    def expected(x):
        return np.einsum("rqijk,aijkmp->rqamp", w, x.mean(2), optimize=True)

    before, opened, after = (
        expected(np.broadcast_to(pre[..., None], post.shape)),
        expected(act),
        expected(post),
    )
    return np.stack((before, opened, after, after + opened * cost.PRICES), axis=-1)


def panel(pair, y, sizes, rates, regimes):
    result = []
    for n in sizes:
        hits = np.arange(n + 1)[:, None]
        ones = np.where(y, hits, n - hits)
        pred = base.old.pool(pair, ones, n)
        votes = np.broadcast_to(ones / n, (3, 1, n + 1, 32))
        w = law(n, rates, regimes)
        result.append(
            np.stack([evaluate(p, y, w) for p in np.concatenate((pred, votes), 1)])
        )
    return np.stack(result, axis=1)


def summary(s):
    if (
        s.ndim != 8
        or s.shape[0] != 3
        or s.shape[2] not in (2, 3)
        or s.shape[4:] != (11, 4, 2, 4)
        or not np.isfinite(s).all()
    ):
        raise ValueError("Unexpected score panel")
    np.testing.assert_allclose(
        s[..., 3], s[..., 2] + s[..., 1] * cost.PRICES, rtol=0, atol=1e-12
    )
    mean = s.mean((1, 3, 6))
    avg = mean[:, :2].mean(1)[..., 3]
    gap = mean[:, :2, 0, 0, 3] - mean[:, :2, 0, 3, 3]
    gain = avg[:, 0, 1] - avg[:, 0, 3]
    advantage = avg[:, [base.ARMS.index(k) for k in base.CONTROLS], 3] - avg[:, 0:1, 3]
    keep = gap[:, 0] >= -0.005
    reverse = gap[:, 1] >= 0.02
    recent = gain >= 0.001
    flags = np.stack(
        (
            keep,
            reverse,
            recent,
            keep & reverse & recent,
            np.abs(advantage[:, 0]) <= 0.001,
            (advantage >= 0.0001).all(1),
        ),
        axis=1,
    )
    out = {
        "mean": mean.tolist(),
        "gap": gap.tolist(),
        "gain": gain.tolist(),
        "advantage": advantage.tolist(),
        "flags": flags.tolist(),
        "byRate": s[:, :, :, :, 0].mean((1, 5)).tolist(),
    }
    if mean.shape[1] == 3:
        excess = mean[:, 2, 0, 3, 3] - mean[:, 2, 0, 1, 3]
        out.update(unrelatedExcess=excess.tolist(), robust=(excess <= 0.005).tolist())
    return out, flags


def report():
    for path, sha in (
        (bound.DEST, LOCK),
        (base.DEST, bound.LOCK),
        (base.old.DEST, base.LOCK),
    ):
        source.prev.verify(path, sha)
    cases, y, _ = base.old.inputs()
    with np.load(bound.RAW) as f:
        lower = f["lower"][80]
    raw = {"cases": cases}
    doc = {
        "run": 5684,
        "registration": REG,
        "source": LOCK,
        "prior": 0.8,
        "panels": PANELS,
        "arms": base.ARMS,
        "controls": base.CONTROLS,
        "gates": base.GATES,
        "seeds": base.old.old.live.fusion.SEEDS,
        "names": base.old.NAMES,
        "prices": cost.PRICES,
        "fields": cost.FIELDS,
        "modes": MODES,
        "lower": float(lower),
        "axes": {
            "scores": "seed size regime rate arm mode price field",
            "mean": "seed regime arm mode field",
            "flags": "seed gate",
            "byRate": "seed regime rate mode field for hidden",
            "gap": "seed regime all minus weighted",
            "gain": "seed recent minus weighted",
            "advantage": "seed control minus hidden",
        },
    }
    flags = []
    with np.load(base.old.RAW) as g, np.load(base.RAW) as f:
        for label, sizes, rates, regimes in (
            (PANELS[0], base.SIZES, base.Q, base.REGIMES),
            (PANELS[1], SIZES, RATES, REGIMES),
        ):
            doc[label] = {"sizes": sizes, "rates": rates, "regimes": regimes}
            for name in base.old.NAMES:
                s = panel(g[name + "_pair"], y, sizes, rates, regimes)
                if label == PANELS[0]:
                    np.testing.assert_allclose(
                        s[..., :3, :, :],
                        f[name + "_scores"][..., :3, :, :],
                        rtol=0,
                        atol=1e-12,
                    )
                    loss = s.mean((1, 3, 6))[..., 3, 3]
                    if (0.8 * loss[:, 0] + 0.2 * loss[:, 1] + 1e-12 < lower).any():
                        raise ArithmeticError("Below prior-weighted bound")
                prefix = label + "_" + name + "_"
                doc[label][name], tests = summary(s)
                flags.append(tests)
                raw[prefix + "scores"] = s
                raw[prefix + "flags"] = tests
                print(label, name, flush=True)
            np.testing.assert_array_equal(
                raw[label + "_qwen_scores"][:, :, :, :, -1],
                raw[label + "_gemma_scores"][:, :, :, :, -1],
            )
    for key, value in zip(base.GATES, np.stack(flags).all((0, 1)), strict=True):
        doc[key] = bool(value)
    doc["robust"] = all(all(doc["fresh"][name]["robust"]) for name in base.old.NAMES)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "prior",
            "panels",
            "names",
            "seeds",
            "arms",
            "controls",
            "gates",
            "prices",
            "fields",
            "modes",
        ),
    )
