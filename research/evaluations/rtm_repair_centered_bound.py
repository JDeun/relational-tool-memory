"""R6805. Retrospective limits for common gating and mixing two signed sources."""

from fractions import Fraction
from itertools import pairwise

import numpy as np
import rtm_repair_centered_data as src
import rtm_repair_pivot_bound as prior

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6805, "bound")
DIRECT = ("soft", "sharp", "hard", "conditional")
EPS = 1e-12


def scan(x, y, edge):
    """Maximize mean signed utility over every exact root and open interval.

    One threshold changes the signed payoff by twice its oriented edge.
    At that threshold the vote is zero, so apply one half of the change.
    Coincident roots move together, including roots at either endpoint.
    """
    if (
        edge.ndim != 1
        or not edge.size
        or x.shape != edge.shape
        or y.shape != edge.shape
        or not np.isfinite([x, y, edge]).all()
        or abs(edge).max() > 1 + EPS
    ):
        raise ValueError("Expected finite aligned source and utility vectors")
    zero, one = Fraction(0), Fraction(1)
    jumps = {zero: zero, one: zero}
    total = zero
    for row in zip(x, y, edge, strict=True):
        a, b, value = (Fraction(float(v)) for v in row)
        total += value * ((b < 0) - (b > 0))
        slope = a + b
        if slope:
            root = b / slope
            if zero <= root <= one:
                jumps[root] = jumps.get(root, zero) + (value if slope > 0 else -value)
    best, q = total, zero
    roots = sorted(jumps)
    for left, right in pairwise(roots):
        total += jumps[left]
        if total > best:
            best, q = total, (left + right) / 2
        total += jumps[right]
        if total > best:
            best, q = total, right
    return q, float(best / edge.size)


def mixtures(history, edge):
    if (
        history.shape != (2, 48, 2, 2, 16, 2, 2)
        or edge.shape != (48, 2, 2, 16)
        or not np.isfinite(history).all()
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + EPS
    ):
        raise ValueError("Unexpected history or payoff array")
    x, y = np.moveaxis(history.sum(-1, dtype=float), -1, 0)
    if max(abs(x).max(), abs(y).max()) > 1 + 1e-6:
        raise ValueError("Invalid signed channel sum")
    point = np.maximum(np.sign(x) * edge, -np.sign(y) * edge)
    paths = np.empty(x.shape[:-1])
    q = np.empty_like(paths)
    ratios = []
    for i in np.ndindex(paths.shape):
        chosen, paths[i] = scan(x[i], y[i], edge[i[1:]])
        q[i] = float(chosen)
        ratios.append(str(chosen))
    if (
        (paths > point.mean(-1) + EPS).any()
        or (paths + EPS < (np.sign(x) * edge).mean(-1)).any()
        or (paths + EPS < (-np.sign(y) * edge).mean(-1)).any()
    ):
        raise ValueError("Invalid source mixture optimum")
    return {
        "commonQ": q,
        "commonQExact": np.array(ratios).reshape(paths.shape),
        "commonRate": 0.61375 + 0.21375 * paths.mean(1),
        "endpointRate": 0.61375 + 0.21375 * point.mean((1, 4)),
        "cleanRate": np.broadcast_to(
            0.61375 + 0.21375 * abs(edge).mean((0, 3)), (2, 2, 2)
        ).copy(),
    }


def bound(history, sign, edge):
    if sign.shape != (2, 15, 48, 2, 2, 16) or not np.isin(sign, (-1, 0, 1)).all():
        raise ValueError("Unexpected signed reader actions")
    edge = edge.astype(float)
    out = mixtures(history, edge)
    np.testing.assert_array_equal(
        sign[:, src.ARMS.index("internal")], sign[:, src.ARMS.index("restored")]
    )
    roles = ("off", "internal", *DIRECT)
    votes = sign[:, [src.ARMS.index(name) for name in roles]]
    out.update(prior.limits(votes, edge))
    check = np.empty_like(out["upper"])
    for m, c, g, j in np.ndindex(check.shape):
        a = votes[m, :, :, c, g]
        check[m, c, g, j] = prior.audit.boundary(
            a[0], a[1], a[2 + j], edge[:, c, g], out["needed"][m, c, g, j]
        )[0]
    np.testing.assert_allclose(check, out["upper"], rtol=0, atol=EPS)
    out["upperError"] = abs(out["upper"] - check)
    rates = 0.61375 + 0.21375 * (sign * edge).mean((2, 5))
    direct = rates[:, [src.ARMS.index(name) for name in DIRECT]]
    best = direct.max(1)
    internal = rates[:, src.ARMS.index("internal")]
    if (
        internal[..., None] - np.moveaxis(direct, 1, -1) > out["upper"] + EPS
    ).any() or (best > out["cleanRate"] + EPS).any():
        raise ValueError("A realized gain is above the optimistic bound")
    count = (votes[:, 1] != votes[:, -1]).sum((1, 4))
    np.testing.assert_array_equal(count / prior.N, out["disagree"][..., -1])
    out.update(
        directBest=best,
        internalRate=internal,
        internalGain=internal - best,
        commonGain=out["commonRate"] - best,
        endpointGain=out["endpointRate"] - best,
        cleanGain=out["cleanRate"] - best,
        conditionalCount=count,
        disagreeConditional=count / prior.N,
    )
    return out


def report():
    data = io.load(src.file(6799, "data"), PINS[6799])
    score = io.load(src.file(6803, "score"), PINS[6803])
    decision = io.load(src.file(6804, "decision"), PINS[6804])
    out = bound(data["history"], score["sign"], score["edge"])
    np.testing.assert_array_equal(out["conditionalCount"], decision["conditionalCount"])
    np.testing.assert_allclose(
        out["internalGain"], decision["lead"][..., 2], rtol=0, atol=EPS
    )
    for record in (score, decision):
        direct = record["rate"][:, [src.ARMS.index(n) for n in DIRECT]]
        np.testing.assert_allclose(out["directBest"], direct.max(1), rtol=0, atol=EPS)
        np.testing.assert_allclose(
            out["internalRate"],
            record["rate"][:, src.ARMS.index("internal")],
            rtol=0,
            atol=EPS,
        )
    return {
        "run": 6805,
        "registration": REG,
        "sources": [PINS[n] for n in (6799, 6803, 6804)],
        "models": src.MODELS,
        "direct": DIRECT,
        "cases": prior.N,
        "target": prior.ceiling.TARGET,
        "layout": (
            "Model, condition, population. Individual gate bounds append direct reader. "
            "Optimistic is the minimum of four upper bounds with both readers enabled "
            "or disabled together, allowing a different gate per opponent. Edits is "
            "the maximum necessary count as in R6797. Both are retrospective. Rate "
            "fields give recovery and Gain subtracts the best always-on direct rate. "
            "Common uses one q per ticket within that cell over all paths. CommonQ "
            "and its exact fraction insert ticket after model. Endpoint optimizes q "
            "per decision, and clean uses the true payoff direction without source "
            "constraints. These oracle rates use outcomes and cannot be deployed. "
            "The two mixture limits apply to signed linear combinations only, with "
            "ties splitting utility equally."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
