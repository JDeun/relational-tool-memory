"""R7040. Learn which endpoint is active and quantify the sign-only ceiling."""

import numpy as np
import rtm_repair_aliasbind_policy as policy

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7040, "score")
COMMIT = "d34ee8bf6cfb7eb4a8e748bf270dda045bf3a022"
LOCK = "ed971452de5e6f3889a12c2db8e916774f1b71f15fdddc52d56f5350703d133a"
Q = np.array([0.0, 0.05, 0.3, 0.5, 1.0])
RULES = ("old", "inspectConflict", "always", "random", "normal")


def distribution(q):
    if q.ndim != 1 or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("Invalid change probability")
    e = 0.10
    cost = 0.08
    ask = 2 * e * (1 - e)
    # Disagreement is resolved by a perfect current call. Matching stale
    # receipts both point in the wrong direction with probability (1-e)^2.
    first = (1 - q) * e + q * (1 - e)
    selective = (1 - q) * e**2 + q * (1 - e) ** 2
    misses = np.stack(
        [first, selective, np.zeros_like(q), first * (1 - ask), np.full_like(q, 0.5)],
        axis=1,
    )
    calls = np.tile([0, ask, 1, ask, 0], (len(q), 1))
    joint = (
        np.where(
            np.eye(2, dtype=bool), 1 - misses[..., None, None], misses[..., None, None]
        )
        / 2
    )
    joint[:, 4] = np.array([[0.5, 0], [0.5, 0]])
    cutoff = (cost * (1 - ask) - e**2) / (1 - 2 * e)
    return {
        "q": q,
        "joint": joint,
        "calls": calls,
        "miss": misses,
        "risk": misses + cost * calls,
        "cutoff": np.asarray(cutoff),
    }


def evaluate(choice, index, joint):
    truth = np.array([1, -1])[:, None] * (1 - 2 * index[:, 2])
    if choice.shape != (2, 7, 2, 64) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Expected paired predictions")
    # The sign of a correct choice equals the side times the true map.
    signed = np.einsum("qrdm,bkmt,dt->qrbkt", joint, choice, truth)
    rate = 0.5 + signed / 2
    identity = rate[:, :4, :, 0] - rate[:, :4, :, 2:4].mean(3)
    np.testing.assert_allclose(identity, 0, atol=1e-12, rtol=0)
    return rate, abs(identity).max(-1)


def compare(rate, index, passed):
    def gap(keep):
        avg = rate[1][..., keep].mean(-1)
        focus = avg[1, :, 0]
        return np.column_stack(
            [focus - avg[1, :, 1], focus - avg[1, :, 2:].max(-1), focus - avg[3, :, 0]]
        )

    delta = gap(np.ones(64, bool))
    leave = np.stack([gap(index[:, 0] != g) for g in range(8)])
    accepted = (
        passed[:, None]
        & (delta >= np.array([0.05, 0.01, 0.01]) - 1e-12)
        & (leave.min(0) > 1e-12)
    )
    return {
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "unique": accepted[:, 1],
        "mean": rate.mean(-1),
    }


def report():
    if LOCK != PINS[7039]:
        raise ValueError("Changed map decisions")
    data = io.load(src.DEST, PINS[7036])
    frozen = io.load(policy.DEST, LOCK)
    out = distribution(Q)
    rate, error = evaluate(frozen["choice"], data["index"], out["joint"])
    out.update(rate=rate, identityError=error)
    out.update(compare(rate, data["index"], frozen["passed"]))
    primary = out["risk"][1]
    out["useful"] = np.asarray(
        primary[2] - primary[1] >= 0.01 - 1e-12
        and primary[3] - primary[1] >= 0.04 - 1e-12
    )
    return {
        "run": 7040,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7039)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": policy.METHODS,
        "rules": RULES,
        "layout": "q and rule, then true and inferred orientation for joint or backbone, reader and ticket for rate. Risk is mapping error + .08 per fresh call. Delta columns compare inside with disabled, best direct and matched random inspection. First four rules have balanced map estimates.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
