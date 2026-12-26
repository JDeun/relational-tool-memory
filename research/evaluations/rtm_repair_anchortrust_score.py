"""R6974. Exact expectations over clean, noisy, stale and inverted controls."""

import numpy as np
import rtm_repair_anchortrust_policy as src
import rtm_repair_echo_law as echo

io, PINS = src.io, src.PINS
DEST = src.file(6974, "score")
LOCK = "177f67b241995835086a1b6a7d3a2d964629e6a4910d8706d741858abe8ff36b"
COMMIT = "e63f038630eab3031b54d082465968b268a639f6"
ENV = ("nominal", "clean", "iid10", "common10", "common35", "switch", "reversed")


def distributions(obs):
    if obs.shape != (81, 4) or len(np.unique(obs, axis=0)) != 81:
        raise ValueError("Need every ordered observation")
    fires = (obs != 0).sum(1)
    base = (4 / 7) ** fires * (3 / 7) ** (4 - fires)

    def world(error, common, x=obs):
        return base * np.stack([src.likelihood(x, p, error, common) for p in (1, -1)])

    mass = np.stack(
        [
            world(0.1, 0.25),
            world(0, 0),
            world(0.1, 0),
            world(0.1, 1),
            world(0.35, 1),
            world(0.1, 0, obs * [-1, -1, 1, 1]),
            world(1, 1),
        ]
    )
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-14)
    return mass


def ticket(choice, side, paths, mu):
    # Current observation law is held fixed in every historical scenario.
    p = (paths[0] < 0) @ np.array([3.0, 4.0]) / 7
    response = np.stack([p, 1 - p], axis=1) @ mu / 2
    signed = np.diff(choice.astype(float), axis=5).squeeze(5).mean(3) / 2
    role = np.stack(
        [response[:, :, (side != i).astype(int)].transpose(0, 2, 1) for i in range(2)],
        axis=1,
    )
    return 0.5 + 0.25 * np.einsum("brgstz,pstz->gpbrt", signed, role)


def evaluate(mass, p, hit):
    h, grid, stop = p["h"], p["grid"], p["stop"]
    if (
        abs(h).max() > 1
        or not np.isin(h, grid).all()
        or not np.isin(stop, np.arange(5)).all()
    ):
        raise ValueError("Invalid forecasts")
    # Posterior lookup is exact, including both IEEE encodings near 0.8.
    mix = np.einsum("epn,rng->erpg", mass, h[:, :, None] == grid) / 2
    rate = np.einsum("erpg,gpbmt->erbmt", mix, hit, optimize=True)
    sign = np.array([1.0, -1.0])
    brier = (
        np.einsum("epn,rpn->er", mass, ((h[:, None, :] - sign[None, :, None]) / 2) ** 2)
        / 2
    )
    accuracy = 0.5 + 0.25 * np.einsum("epn,rn,p->er", mass, np.sign(h), sign)
    abstain = np.einsum("en,rn->er", mass.mean(1), h == 0)
    calls = np.einsum("en,rn->er", mass.mean(1), 2 * stop)
    return {
        "mass": mass,
        "rate": rate,
        "mean": rate.mean(-1),
        "brier": brier,
        "pathAccuracy": accuracy,
        "abstain": abstain,
        "calls": calls,
    }


def compare(rate, pair, passed):
    def margin(x):
        m = x.mean(-1)
        return m[:, 0] - m[:, 1:].max(-1)

    main = rate[0, 0]
    gap = margin(main)
    leave = np.stack([margin(main[..., (pair != i).all(1)]) for i in range(8)])
    return {
        "gap": gap,
        "leave": leave,
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12) & passed,
    }


def report():
    if PINS[6973] != LOCK:
        raise ValueError("Unfrozen policy")
    old = src.old
    p = io.load(src.DEST, LOCK)
    data = io.load(old.src.DEST, PINS[6967])
    prior = io.load(old.DEST, PINS[6970])
    law = io.load(echo.DEST, PINS[6926])
    pair, side, *_ = old.src.keys()
    np.testing.assert_array_equal(pair, data["pair"])
    hit = ticket(p["choice"], side, data["pathSign"], law["mu"])
    out = evaluate(distributions(p["obs"]), p, hit)
    out.update(compare(out["rate"], pair, prior["passed"]))
    return {
        "run": 6974,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6973)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rules": src.RULES,
        "environments": ENV,
        "methods": old.src.METHODS,
        "layout": "Mass given environment and true path (cache, source). Rate by environment, rule, model, reader and ticket. Brier, path accuracy (ties count half), abstention and expected extra control calls per environment and rule. Gap and leave use nominal adaptive95.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
