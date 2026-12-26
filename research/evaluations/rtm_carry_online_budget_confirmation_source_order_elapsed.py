"""R5727. Age and corruption as separate reasons to discount a confirmation."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_limit as prev
from rtm_carry_online_budget_confirmation_source_order_elapsed_audit import audit

check, source = prev.check, prev.source
REG = "aff86cd4e585850ba0792cad6743a53b75dc48b7"
LOCK = "fc482ec1540a5e0e4caa7cfaf989175e887bfc77083b4b1875ef20733f07a0ab"
DEST = check.ROOT / "rtm-autoresearch-5727-confirmation-source-order_elapsed.json"
RAW = DEST.with_suffix(".npz")
N = 4096
SEEDS = (572700, 572701)
KAPPA = 0.14
GRID = np.arange(201) / 200
BITS = np.asarray(list(np.ndindex(2, 2, 2)))
ARMS = ("full", "ageOnly", "errorOnly", "pattern", "oracle")
FIELDS = ("loss", "check", "estimateMSE", "excess")
KEYS = (
    "run",
    "registration",
    "source",
    "seeds",
    "size",
    "kappa",
    "arms",
    "fields",
    "price",
    "margin",
    "directions",
)
EPS = 0.001
PRICE = prev.prev.PRICE


def sample(seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    long = rng.integers(2, size=(n, 3)).astype(bool)
    u, v = rng.random((2, n, 3))
    d = np.stack([np.where(kind, 2 + 4 * u, 0.05 + 0.3 * u) for kind in (long, ~long)])
    e = np.stack([np.where(kind, 0.3 + 0.18 * v, 0.06 * v) for kind in (long, ~long)])
    return rng, d, e


def training():
    rng, dt, error = sample(SEEDS[0], N)
    d, e = dt[0], error[0]
    flip = rng.random(d.shape) < -np.expm1(-2 * KAPPA * d) / 2
    state = np.empty((N, 4), bool)
    state[:, 0] = rng.integers(2, size=N)
    state[:, 1:] = state[:, :1] ^ np.logical_xor.accumulate(flip, axis=1)
    s = rng.integers(2, size=state.shape)
    t = np.where(state, s, rng.integers(2, size=state.shape))
    damaged = rng.random(d.shape) < e
    matches = s[:, :3] == (t[:, :3] ^ damaged)
    label = s[:, 3] == t[:, 3]
    return {
        "dt": d,
        "error": e,
        "sentinel": s,
        "target": t,
        "damaged": damaged,
        "state": state,
        "matches": matches,
        "label": label,
    }


def forward(d, e, x, k):
    # Leading dimensions can enumerate the rate grid or observation patterns.
    if d.shape[-1] != 3 or e.shape[-1] != 3 or x.shape[-1] != 3:
        raise ValueError("Expected three events")
    p = 0.5
    evidence = 1.0
    for j in range(3):
        likelihood = np.where(x[..., j], 1 - e[..., j], e[..., j])
        weighted = p * likelihood
        total = weighted + (1 - p) * 0.5
        if (total <= 0).any():
            raise ValueError("Impossible pattern")
        evidence = evidence * total
        p = 0.5 + (weighted / total - 0.5) * np.exp(-2 * k * d[..., j])
    return evidence, p


def assumptions(d, e, arm):
    if arm not in ARMS[:3]:
        raise ValueError("Unknown fit")
    return (
        np.ones_like(d) if arm == "errorOnly" else d,
        np.zeros_like(e) if arm == "ageOnly" else e,
    )


def fit(d, e, x, label):
    curves = []
    for arm in ARMS[:3]:
        values = []
        for g in np.array_split(GRID, 8):
            evidence, p = forward(*assumptions(d, e, arm), x, g[:, None])
            joint = evidence * np.where(label, (1 + p) / 2, (1 - p) / 2)
            # At k=0 and e=0 a posterior can still assign mass to independent.
            with np.errstate(divide="ignore"):
                values.extend(-np.log(joint).mean(-1))
        curves.append(values)
    curves = np.array(curves)
    if not np.isfinite(curves).all():
        raise ArithmeticError("Nonfinite likelihood")
    i = x @ [4, 2, 1]
    counts = np.bincount(i, minlength=8)
    hits = np.bincount(i[label], minlength=8)
    pattern = np.clip(2 * (hits + 1) / (counts + 2) - 1, 0, 1)
    return GRID[curves.argmin(1)], curves, pattern


def policy(p, q):
    ask = prev.prev.use(q)
    cost = 0.25 + np.where(ask, (0.11 + q**2 - 2 * p * q) / 9, 0.0)
    return ask, cost


def calculate(d, e, params, pattern):
    mass, p = forward(d[:, None], e[:, None], BITS, KAPPA)
    independent = audit(d, e, KAPPA)
    for a, b in zip(independent, (mass, p), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-12, rtol=0)
    vals = [
        forward(*assumptions(d[:, None], e[:, None], arm), BITS, k)[1]
        for arm, k in zip(ARMS[:3], params, strict=True)
    ]
    estimates = np.stack((*vals, np.broadcast_to(pattern, p.shape), p), -1)
    ask, loss = policy(p[..., None], estimates)
    regret = loss - loss[..., -1:]
    if regret.min() < -1e-12:
        raise ArithmeticError("Invalid bound")
    summary = np.stack(
        [
            np.einsum("nh,nha->a", mass, y) / len(d)
            for y in (loss, ask, (p[..., None] - estimates) ** 2, regret)
        ],
        axis=1,
    )
    return mass, p, estimates, ask, summary


def contrasts(a, b):
    # Hold match pattern fixed. Weight each direction by the destination law.
    items = []
    for old, new in ((a, b), (b, a)):
        mass, p, est, ask, _ = new
        _, _, prior, before, _ = old
        _, blind = policy(p[..., None], prior)
        _, updated = policy(p[..., None], est)
        # The first field is conditional on a changed anchor. The other fields
        # include stable episodes and therefore the actual opportunity to query.
        changed = before != ask
        regret = blind - updated
        items.append(
            np.stack(
                [
                    np.einsum("nh,nha->a", mass, y) / len(p)
                    for y in (changed, changed * 2 / 3, regret)
                ],
                -1,
            )
        )
    return np.stack(items)


def report():
    source.prev.verify(prev.DEST, LOCK)
    tr = training()
    params, curves, pattern = fit(tr["dt"], tr["error"], tr["matches"], tr["label"])
    _, d, e = sample(SEEDS[1], N)
    # Quadrants 00 and 01 provide matched and reversed combinations. The two
    # opposite-age quadrants support interventions keeping error fixed.
    cells = [calculate(d[i], e[j], params, pattern) for i, j in np.ndindex(2, 2)]
    mass, p, est, ask, metrics = map(np.stack, zip(*cells, strict=True))
    comparisons = np.stack(
        [
            [contrasts(cells[0], cells[2]), contrasts(cells[1], cells[3])],
            [contrasts(cells[0], cells[1]), contrasts(cells[2], cells[3])],
        ]
    )
    effects = comparisons.mean((1, 2))
    headroom = metrics[:2, 0, 3].mean()
    gains = metrics[1, 1:4, 0] - metrics[1, 0, 0]
    changes = effects[:, 0, 0]
    doc = {
        "run": 5727,
        "registration": REG,
        "source": LOCK,
        "seeds": SEEDS,
        "size": N,
        "kappa": KAPPA,
        "price": PRICE,
        "margin": EPS,
        "arms": ARMS,
        "fields": FIELDS,
        "directions": ("age", "error"),
        "params": params.tolist(),
        "headroom": float(headroom),
        "canBeatFitted": bool(headroom >= EPS),
        "gains": gains.tolist(),
        "flipRates": changes.tolist(),
        "passCues": bool((gains[:2] >= EPS).all() and (changes >= 0.01).all()),
        "axes": {
            "dt/error": "training history by time",
            "sentinel/target/state": "training audit before corruption incl. current event",
            "matches/label": "observed 3 historical matches and actual fourth agreement",
            "curve": "fit arm grid negative mean log-likelihood",
            "testD/testE": "original/complemented range, trial, time",
            "mass/p": "quadrant 00 01 10 11 by trial, match pattern. Mass and true posterior",
            "estimates/ask": "as p by arm. Check conditional on anchor change",
            "metrics": "quadrant arm field, primary 00 01",
            "contrasts": "cue, comparison, direction, arm, conditional flip / all-episode flip / excess using stale cue",
            "effects": "contrasts averaged on comparison and direction",
        },
    }
    return doc, dict(
        **tr,
        grid=GRID,
        curve=curves,
        fit=params,
        pattern=pattern,
        testD=d,
        testE=e,
        mass=mass,
        p=p,
        estimates=est,
        ask=ask,
        metrics=metrics,
        contrasts=comparisons,
        effects=effects,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)
