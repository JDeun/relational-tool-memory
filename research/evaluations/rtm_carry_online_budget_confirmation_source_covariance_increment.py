"""R5767. Extra value of a single internal read above five direct signals."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_shrink_score as prior

score = prior.score
metrics = prior.diagnostic.metrics
DEST = score.path(5767, "holdout_increment")
REG = "baa2264eacb34fad69e817277d24d3aa3762bd80"
ARMS = ("hidden", "off", "preMLP", "coefficients", "rotated")
DIRECT = ("product", "mlp", "raw", "sameType", "recent")
PENALTY = 0.25
KEYS = (
    "run",
    "registration",
    "inputDigest",
    "arms",
    "direct",
    "names",
    "seeds",
    "flows",
    "penalty",
    "margin",
    "fee",
)


def fit(x, z, target, hist):
    """Fit candidates jointly using the Schur complement; check by full solves."""
    n, k, width = x.shape
    if (
        z.shape != (n, k, len(ARMS))
        or width != 5
        or hist.shape != (n, 32)
        or target.shape != (n, k)
    ):
        raise ValueError("Bad signal layout")
    result = np.zeros((n, k, len(ARMS), 6))
    if (hist >= np.arange(n)[:, None]).any() or (hist < -1).any():
        raise ValueError("Expected a strictly earlier history")
    for first in range(0, n, 64):
        rows = slice(first, first + 64)
        h = hist[rows]
        active = h >= 0
        usable = active.sum(axis=1) >= 8
        mask = active[:, :, None, None]
        a = x[h.clip(min=0)] * mask
        b = z[h.clip(min=0)] * mask
        y = target[h.clip(min=0)]
        gram = np.einsum("btkd,btke->bkde", a, a) + PENALTY * np.eye(5)
        cross = np.einsum("btkd,btke->bkde", a, b)
        rhs = np.einsum("btkd,btk->bkd", a, y)
        second = np.einsum("btkd,btk->bkd", b, y)
        norm = np.square(b).sum(axis=1) + PENALTY
        beta = np.linalg.solve(gram, rhs[..., None])[..., 0]
        loading = np.linalg.solve(gram, cross)
        denom = norm - (cross * loading).sum(axis=2)
        alpha = (second - np.einsum("bkde,bkd->bke", cross, beta)) / denom
        shared = beta[:, :, None, :] - loading.swapaxes(-1, -2) * alpha[..., None]
        all_params = np.concatenate([shared, alpha[..., None]], axis=-1)
        # The other solve sees only the six-column design, not the partial fit.
        for j in range(len(ARMS)):
            design = np.concatenate([a, b[..., j : j + 1]], axis=-1)
            matrix = design.transpose(0, 2, 1, 3)
            xt = matrix.swapaxes(-1, -2)
            check = np.linalg.solve(
                xt @ matrix + PENALTY * np.eye(6), xt @ y.transpose(0, 2, 1)[..., None]
            )
            np.testing.assert_allclose(
                check[..., 0], all_params[:, :, j, :], rtol=0, atol=1e-11
            )
        result[rows] = all_params * usable[:, None, None, None]
    return result


def evaluate(v):
    probs, y = v["forecasts"], v["y"]
    n = len(y)
    idx = [metrics.ARMS.index(k) for k in (*DIRECT, *ARMS)]
    before, _, post = score.loss.forecast(probs[..., idx, :])
    ask = score.loss.actions(probs[..., metrics.ARMS.index("off"), :])
    early = ask & (y == 0)[:, None, None]
    final = np.where(early[..., None], 0.0, np.where(ask[..., None], post, before))
    base = final[..., len(DIRECT) + ARMS.index("off")]
    changes = (final - base[..., None]).reshape(n, 6, -1)
    x, z = changes[..., :5], changes[..., 5:]
    target = (y == 2)[:, None] - base.reshape(n, 6)
    hist = metrics.cv.history(v)
    np.testing.assert_array_equal(v["history"], hist)
    params = fit(x, z, target, hist)
    direct = np.einsum("nkd,nkad->nka", x, params[..., :5])
    shift = direct + z * params[..., 5]
    pred = np.clip(base[..., None] + shift.reshape(n, 2, 3, 5), 0, 1)
    if pred[early].any():
        raise ArithmeticError("An early result must be final")
    cost = (pred - (y == 2)[:, None, None, None]) ** 2 + score.loss.FEE * ask[..., None]
    delta = cost[..., 1:] - cost[..., :1]
    ci = score.loss.bootstrap(delta, v["start"])
    wins = (delta.mean(axis=0) >= score.MARGIN) & (ci[..., 0] > 0)
    passes = wins.all(axis=-1)
    summary = {
        "loss": cost.mean(0),
        "interval": ci,
        "difference": delta.mean(0),
        "wins": wins,
        "passes": passes,
        "meanExtraWeight": params[..., 5].mean(0).reshape(2, 3, 5),
        "accuracy": ((pred >= 0.5) == (y == 2)[:, None, None, None]).mean(0),
    }
    doc = {
        **{k: x.tolist() for k, x in summary.items()},
        "rows": n,
        "count": int(passes.sum()),
        "passed": bool(passes.all()),
    }
    return doc, {
        **summary,
        "predictions": pred,
        "costs": cost,
        "weights": params.reshape(n, 2, 3, 5, 6),
        "ids": v["ids"],
        "history": hist,
        "ask": ask,
    }


def report():
    score.source.prev.verify(prior.held.DEST, prior.LOCK)
    doc = {
        "run": 5767,
        "registration": REG,
        "inputDigest": prior.LOCK,
        "arms": ARMS,
        "direct": DIRECT,
        "names": score.BONES,
        "seeds": prior.held.check.live.SEEDS,
        "flows": prior.held.data.REPOS,
        "margin": score.MARGIN,
        "fee": score.loss.FEE,
        "penalty": PENALTY,
        "axes": {
            "weights": "row model seed arm then five shared coefficients and one extra",
            "difference": "arm minus hidden cost in arms[1:] order",
        },
    }
    raw = {}
    with np.load(prior.held.DEST.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(f["arms"], metrics.ARMS)
        for name in doc["flows"]:
            v = {
                k: f[name + "_" + k]
                for k in ("forecasts", "y", "history", "start", "duration", "ids", "pr")
            }
            doc[name], data = evaluate(v)
            raw.update({name + "_" + k: a for k, a in data.items()})
    doc["passed"] = all(doc[k]["passed"] for k in doc["flows"])
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
