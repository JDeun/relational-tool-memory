"""R7009. Predict the requested role and the historical direction separately."""

import numpy as np
import rtm_repair_commonflip_policy as prior
import rtm_repair_dispatch_policy as text

src = prior.src
io, PINS = src.io, src.PINS
REG = "7cf04d11198130ee3b4db774fba2df671d18efa9"
base = prior.prior.base
vote = base.read.vote
FEATURES = ((0, 3), (0,), (1, 3), (2, 3), (1,), (2,), (3,))
METHODS = (
    *prior.METHODS,
    "sharedLex",
    "sharedOnly",
    "blankLex",
    "routeLex",
    "blankOnly",
    "routeOnly",
    "lexOnly",
    "sharedLexExact",
    "sharedLexRaw",
    "strong",
    "sharedLexHard",
    "sharedLexStatic",
    "blankLexHard",
    "routeLexHard",
)
DIRECT = (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 16, 19, 20)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-roletrust-{label}.json"


DEST = file(7009, "policy")


def features(raw, route):
    return np.column_stack(
        [
            *(base.paired(raw, key) for key in ("shared", "blank", "route")),
            np.repeat(text.lexical(route.ravel()), 8),
        ]
    )


def fit(x, y):
    """Logistic regression on RMS-scaled training features, returned in raw units."""
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isin(y, [-1, 1]).all()
    ):
        raise ValueError("Invalid binary calibration data")
    scale = np.sqrt(np.mean(x * x, axis=0))
    if not (scale > 0).all():
        raise ValueError("Feature missing from calibration")
    design = y[:, None] * x / scale
    beta = np.zeros(len(scale))
    for _ in range(50):
        p = 0.5 - 0.5 * np.tanh((design @ beta) / 2)
        grad = 0.01 * beta - design.T @ p / len(p)
        if abs(grad).max() < 1e-14:
            return beta / scale
        hess = (design.T * (p * (1 - p))) @ design / len(p) + 0.01 * np.eye(len(scale))
        beta -= np.linalg.solve(hess, grad)
    raise ValueError("Role regression did not converge")


def train():
    old = src.previous
    _, side, *_ = old.keys()
    y = np.repeat(np.where(side[:, None] == np.arange(2), 1, -1).ravel(), 8)
    data = io.load(old.DEST, PINS[6988])
    coef = np.zeros((2, len(FEATURES), 4))
    for j, model in enumerate(src.MODELS):
        raw = io.load(old.file(6989 + j, model), PINS[6989 + j])
        x = features(raw, data["route"])
        for k, cols in enumerate(FEATURES):
            coef[j, k, list(cols)] = fit(x[:, cols], y)
    return coef


def predict(raw, route, weights, coef, grid):
    x = features(raw, route)
    soft = np.tanh((coef @ x.T) / 2)
    hard = vote(x.T)
    i = np.arange(1024)
    idx = base.read.base.unpack(i).astype(int)
    d, u, z = base.read.layer.rows(64).T
    explicit = np.column_stack([u, u * z])
    plane = src.paired(raw["sharedPlane"])
    calibrated = np.sign(plane @ weights)
    original = np.sign(plane)
    roles = []
    choices = []
    for h in grid:
        j = i ^ int(h < 0)
        signs = calibrated[j].copy()
        older = original[j].copy()
        if h < 0:
            signs[:, 1] *= -1
            older[:, 1] *= -1
        common = soft[0, j]
        role = np.stack(
            [
                hard[0, j],
                hard[0, j],
                *hard[1:],
                *np.tanh(x[:, 1:3].T / 4),
                *soft[:, j],
                common,
                common,
                np.zeros_like(u),
                vote(common),
                soft[0],
                vote(soft[2]),
                vote(soft[3]),
            ]
        )
        bits = np.broadcast_to(explicit, (*role.shape, 2)).copy()
        bits[[0, 15]] = older
        bits[[1, 7, 8, 17]] = signs
        bits[18] = calibrated
        choice = vote(base.old.judge(bits, role, d, h))
        choice[16] = u
        roles.append(role[:, idx])
        choices.append(choice[:, idx])
    return np.stack(choices, 1), np.stack(roles, 1)


def physical(raw, route, weights, coef):
    logits = raw["physicalLogits"].astype(float)
    plane = raw["physicalPlane"].astype(float)
    margins = logits[..., 0] - logits[..., 1]
    delta = margins[:, ::2] - margins[:, 1::2]
    lex = text.lexical(route[:, 0])
    role = np.tanh((coef[0, 0] * delta + coef[0, 3] * lex) / 2)
    signs = np.sign(((plane[:, ::2] - plane[:, 1::2]) / 2) @ weights)
    choice = vote(base.old.judge(signs, role, raw["physicalState"][:, ::2, 0], 0.9))
    picked = vote(role)
    checks = np.array(
        [
            abs(logits[2] - logits[0]).max(),
            abs(plane[2] - plane[0]).max(),
            raw["ordinaryError"].max(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (picked[0] != picked[2]).sum(),
            (choice[0] != choice[2]).sum(),
            (picked[0] != picked[1]).sum(),
            (choice[0] != choice[1]).sum(),
        ]
    )
    return choice, picked, checks


def decisions(panel, captures, coef, grid):
    results = []
    for j, raw in enumerate(captures):
        args = raw, panel["route"], panel["weights"][j], coef[j]
        results.append((*predict(*args, grid), *physical(*args)))
    choice, role, actual, picked, checks = (
        np.stack(x) for x in zip(*results, strict=True)
    )
    passed = (checks[:, :3].max(1) <= 0.002) & (checks[:, 3:6].sum(1) == 0)
    return {
        "coef": coef,
        "grid": grid,
        "choice": choice,
        "role": role,
        "physicalChoice": actual,
        "physicalRole": picked,
        "checks": checks,
        "passed": passed,
    }


def report():
    coef = train()
    panel = io.load(src.DEST, PINS[7000])
    captures = [
        io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7001)
    ]
    old = io.load(prior.DEST, PINS[7006])
    out = decisions(panel, captures, coef, old["grid"])
    np.testing.assert_array_equal(out["choice"][:, :7], old["choice"])
    return {
        "run": 7009,
        "registration": REG,
        "sources": [PINS[n] for n in (6988, 6989, 6990, 7000, 7001, 7002, 7006)],
        "methods": METHODS,
        "features": FEATURES,
        "layout": "R7006 with seven role fits trained only on R6988. Raw slopes over shared, blank, short, lexical. Role is the signed expectation, physicalRole its sign. Actual replay evaluates method 7 at h=0.9.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
