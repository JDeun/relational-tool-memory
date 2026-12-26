"""R5685. Integrate a third hypothesis that old reports were unrelated to current reliability."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_prior as old

base, source, check, cost = old.base, old.source, old.check, old.cost
REG = "6038fe3532e1bbd620c87b37e2083053c4356f2a"
LOCK = "cdd2bbe743697697c2e05a1ec7c90b5c4afa3a658d43504b4f89819d7f195819"
DEST = check.ROOT / "rtm-autoresearch-5685-confirmation-source-pair_unrelated.json"
RAW = DEST.with_suffix(".npz")
PRIOR = (0.6, 0.2, 0.2)
RATES = (0.13, 0.26, 0.42, 0.58, 0.74, 0.87)
SIZES = (9, 11, 12)
REGIMES = (*old.REGIMES, "partial")
PANELS = (*old.PANELS, "independent")
MODES = (*old.beta.MODES, "three")


def posterior(n, k, prior=PRIOR):
    if len(prior) != 3 or min(prior) < 0 or not abs(sum(prior) - 1) < 1e-12:
        raise ValueError("Expected normalized priors")
    yes, no = old.likelihood(n, k)
    # Common factor B(k+1,n-k+1) and the first four terms of the denominator
    # cancel. Only the shared and reversed hypotheses have eight more terms.
    ratio = np.prod((n + 2 + np.arange(4, 12)) / 2.0)
    a = old.beta._log_rising(k.ravel()).reshape(*k.shape, 13)
    b = old.beta._log_rising((n - k).ravel()).reshape(*k.shape, 13)
    h = np.arange(5)

    def support(logs, x, y):
        shared = np.exp(logs)
        recent = np.exp(x[..., h] + y[..., 4 - h])
        return (
            prior[0] * shared
            + prior[1] * shared[..., ::-1, :]
            + prior[2] * ratio * recent[..., None, :]
        )

    one = support(yes, a, b)
    zero = support(no, b, a)
    return one / (one + zero)


def audit(n):
    k = np.linspace(0, n, 33)
    ref = old.beta.predict(n, k[:, None, None], np.arange(9)[:, None], np.arange(5))
    checks = (
        ((1, 0, 0), ref[..., 0]),
        ((0, 1, 0), ref[..., 0][:, ::-1]),
        ((0, 0, 1), ref[..., 1]),
        ((0.5, 0.5, 0), ref[..., 2]),
        ((0.8, 0.2, 0), old.mix(*old.likelihood(n, k), 0.8)),
    )
    err = max(float(abs(posterior(n, k, p) - x).max()) for p, x in checks)
    if not err < 1e-12:
        raise ArithmeticError("Failed limiting prior check")
    return err


def law(n, rates, regimes):
    main = old.law(n, rates, regimes[:3])
    if len(regimes) == 4:
        part = np.stack(
            [
                np.einsum(
                    "i,j,k->ijk",
                    base.mass(n, q),
                    base.mass(8, 0.25 + 0.5 * q),
                    base.mass(4, q),
                )
                for q in rates
            ]
        )
        main = np.concatenate((main, part[None]))
    np.testing.assert_allclose(main.sum((2, 3, 4)), 1.0, rtol=0, atol=1e-12)
    return main


def candidate(p, y, w):
    k = (p.shape[1] - 1) * p
    pred = posterior(p.shape[1] - 1, k)
    truth = y[None, None, :, None, None]
    pre = (pred - truth) ** 2
    opened, p0, p1 = cost._decision(pred, np.asarray(cost.PRICES))
    signal = cost.FLIP + (1 - 2 * cost.FLIP) * truth
    checked = (1 - signal) * (p0 - truth) ** 2 + signal * (p1 - truth) ** 2
    after = np.where(opened, checked[..., None], pre[..., None])

    def expected(x):
        return np.einsum("rqijk,aijkp->rqap", w, x.mean(2), optimize=True)

    early, inspect, end = (
        expected(np.broadcast_to(pre[..., None], after.shape)),
        expected(opened),
        expected(after),
    )
    return np.stack((early, inspect, end, end + inspect * cost.PRICES), axis=-1)


def compare(pair, y, sizes, rates, regimes, baseline):
    scores = []
    for j, n in enumerate(sizes):
        w = law(n, rates, regimes)
        hits = np.arange(n + 1)[:, None]
        ones = np.where(y, hits, n - hits)
        inputs = np.concatenate(
            (
                base.old.pool(pair, ones, n),
                np.broadcast_to(ones / n, (3, 1, n + 1, 32)),
            ),
            axis=1,
        )
        ref = (
            baseline[:, j]
            if baseline is not None
            else np.stack([old.evaluate(p, y, w) for p in inputs])
        )
        x = np.stack([candidate(p, y, w) for p in inputs])
        scores.append(np.concatenate((ref, x[..., None, :, :]), axis=-3))
    return np.stack(scores, axis=1)


def summarize(s):
    panel = np.take(s, [0, 1, 2, 4], axis=5)
    doc, flags = old.summary(panel[:, :, :3])
    np.testing.assert_allclose(
        s[..., 3], s[..., 2] + s[..., 1] * cost.PRICES, rtol=0, atol=1e-12
    )
    doc["mean"] = panel.mean((1, 3, 6)).tolist()
    doc["byRate"] = panel[:, :, :, :, 0].mean((1, 5)).tolist()
    original = s.mean((1, 3, 6))[:, :, :, 3]
    doc["twoHypotheses"] = original.tolist()
    doc["threeMinusTwo"] = (
        np.asarray(doc["mean"])[:, :, 0, 3, 3] - original[:, :, 0, 3]
    ).tolist()
    return doc, flags


def report():
    source.prev.verify(old.DEST, LOCK)
    source.prev.verify(base.old.DEST, base.LOCK)
    cases, y, _ = base.old.inputs()
    raw = {"cases": cases}
    doc = {
        "run": 5685,
        "registration": REG,
        "source": LOCK,
        "prior": PRIOR,
        "panels": PANELS,
        "arms": base.ARMS,
        "controls": base.CONTROLS,
        "gates": base.GATES,
        "seeds": base.old.old.live.fusion.SEEDS,
        "names": base.old.NAMES,
        "prices": cost.PRICES,
        "fields": cost.FIELDS,
        "modes": MODES,
        "rawModes": (*old.MODES, "three"),
        "auditMax": max(audit(n) for n in (*base.SIZES, *old.SIZES, *SIZES)),
        "axes": {
            "scores": "seed size regime rate arm rawMode price field",
            "mean": "seed regime arm mode field",
            "twoHypotheses": "seed regime arm field using 0.8 and 0.2",
            "threeMinusTwo": "seed regime hidden total",
            "flags": "seed gate",
            "byRate": "seed regime rate mode field for hidden",
            "gap": "seed regime all minus three",
            "gain": "seed recent minus three",
            "advantage": "seed control minus hidden",
        },
    }
    flags = []
    with np.load(base.old.RAW) as g, np.load(old.RAW) as f:
        for label, sizes, rates, regimes in (
            (PANELS[0], base.SIZES, base.Q, base.REGIMES),
            (PANELS[1], old.SIZES, old.RATES, old.REGIMES),
            (PANELS[2], SIZES, RATES, REGIMES),
        ):
            doc[label] = {"sizes": sizes, "rates": rates, "regimes": regimes}
            for name in base.old.NAMES:
                prefix = label + "_" + name + "_"
                reference = f[prefix + "scores"] if label in old.PANELS else None
                s = compare(g[name + "_pair"], y, sizes, rates, regimes, reference)
                doc[label][name], tests = summarize(s)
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
    doc["robust"] = all(
        all(doc[k][name]["robust"]) for k in PANELS[1:] for name in base.old.NAMES
    )
    doc["adopt"] = doc["adaptive"] and doc["robust"]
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
            "rawModes",
        ),
    )
