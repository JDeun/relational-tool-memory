"""R6983. Evaluate selective checks under known and unseen change times."""

import numpy as np
import rtm_repair_anchorage_policy as src
import rtm_repair_anchortrust_score as base

io, PINS = src.io, src.PINS
DEST = src.file(6983, "score")
LOCK = "667f3ca9417f3db443f25ba994a1e089dc588a32f774b58c792fb39b936fbc52"
COMMIT = "8a4c14c82f6a64d9f2d94cd3dd4a2ddc8f53bd38"
ENV = (
    "design",
    "nominal",
    "switch",
    "stale1",
    "stale3",
    "common35",
    "reversed",
    "clean",
    "iid10",
)


def distributions(obs):
    past = base.distributions(obs)
    one = base.distributions(obs * [-1, 1, 1, 1])[2]
    three = base.distributions(obs * [-1, -1, -1, 1])[2]
    return np.stack(
        [
            0.75 * past[0] + 0.25 * past[5],
            past[0],
            past[5],
            one,
            three,
            past[4],
            past[6],
            past[1],
            past[2],
        ]
    )


def evaluate(p, mass, hit):
    order = p["sequence"]
    stop = (order >= 0).sum(-1)
    out = base.evaluate(mass, {**p, "stop": stop}, hit)
    risk = out["brier"] + src.COST * out["calls"]
    np.testing.assert_allclose(risk[0, :3], p["value"][:, -1], atol=1e-12, rtol=0)
    inspected = (order[..., None] == np.arange(4)).any(-2)
    coverage = np.einsum("en,rnj->erj", mass.mean(1), inspected)
    np.testing.assert_allclose(coverage.sum(-1) * 2, out["calls"], atol=1e-12, rtol=0)
    out.update(risk=risk, inspected=coverage)
    return out


def compare(rate, pair, passed):
    # Joint role + exact bits from the corresponding internal forward
    # pass (8,18) diagnose transport. They do not remove the write.
    indices = [0, 13]

    def gap(keep):
        m = rate[0, 0][..., keep].mean(-1)
        return np.stack(
            [m[:, k] - np.delete(m, [8, 18, k], axis=1).max(-1) for k in indices],
            axis=1,
        )

    main = gap(np.ones(64, dtype=bool))
    leave = np.stack([gap((pair != j).all(1)) for j in range(8)])
    delta = rate[0, 0].mean(-1)[:, indices] - rate[0, 0].mean(-1)[:, [8, 18]]
    return {
        "gap": main,
        "leave": leave,
        "versusExact": delta,
        "unique": passed & (main >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6982] != LOCK:
        raise ValueError("Predictions changed")
    p = io.load(src.DEST, LOCK)
    mass = distributions(p["obs"])
    old = src.trust.old
    pair, side, *_ = old.src.keys()
    priors = io.load(old.DEST, PINS[6970])
    key = io.load(src.keyed.DEST, PINS[6979])
    data = io.load(old.src.DEST, PINS[6967])
    np.testing.assert_array_equal(data["pair"], pair)
    law = io.load(base.echo.DEST, PINS[6926])
    hit = base.ticket(p["choice"], side, data["pathSign"], law["mu"])
    out = evaluate(p, mass, hit)
    out.update(
        compare(out["rate"], pair, np.column_stack([priors["passed"], key["passed"]]))
    )
    return {
        "run": 6983,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6979, 6982)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rules": src.RULES,
        "methods": src.METHODS,
        "environments": ENV,
        "layout": "R6974 expectations for 19 readers. Risk = Brier + 0.005 per additional control call. Inspected gives probability for each pair from oldest to latest. Gap, leave and versusExact for models and internal readers R6970 and R6979. iid10 is descriptive.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
