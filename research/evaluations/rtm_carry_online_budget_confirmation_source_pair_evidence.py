"""R5687. Price precommitted additional independent evidence, including its reuse."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_feasible as last

source, check, bound, old = last.source, last.check, last.bound, last.old
REG = "43d5cccb463bf58a2ef69b5211ba8c2b52dd4d30"
LOCK = "9769eaafba106f32ca74a2ffc0bc60f4431ce7a23b21f114c696e7443361cbd7"
DEST = check.ROOT / "rtm-autoresearch-5687-confirmation-source-pair_evidence.json"
RAW = DEST.with_suffix(".npz")
EXTRA = (0, 1, 2, 4, 8)
LENGTH = (1, 4, 16, 64)
PRICE = 0.015
ALPHA = bound.ALPHA


def populations(n, m):
    if n not in old.SIZES or m not in EXTRA:
        raise ValueError("Unregistered evidence acquisition")
    mass = old.base.mass
    hits = np.stack(
        [
            np.mean(
                [
                    np.einsum(
                        "i,j,k->ijk",
                        mass(n, q),
                        mass(8, 1 - q if rev else q),
                        mass(4 + m, q),
                    )
                    for q in old.RATES
                ],
                axis=0,
            )
            for rev in (False, True)
        ]
    )
    return 0.5 * np.stack((hits[:, ::-1], hits), axis=-1).reshape(2, -1, 2)


def decide(loss, lower, caps):
    if (
        loss.shape != (5, 101, 2)
        or lower.shape != (5, 101)
        or not np.isfinite(loss).all()
    ):
        raise ValueError("Incomplete evidence grid")
    price = PRICE * np.array(EXTRA)[None, :] / np.array(LENGTH)[:, None]
    paid = loss[None] + price[:, :, None, None]
    optimum = lower[None] + price[:, :, None]
    allowed = bound.ceiling(ALPHA, caps)
    feasible = (
        np.concatenate((paid, paid.mean(-1, keepdims=True)), axis=-1) <= caps
    ).all(-1)
    violation = optimum - allowed
    # Uniform m across regimes. A mixture over the choices of m cannot
    # beat the smallest weighted expected loss of its components.
    impossible = violation.max(-1) > last.TOL
    reject = violation.min(1).max(-1) > last.TOL
    exists = feasible.any(-1)
    if (exists & impossible).any() or (exists.any(1) & reject).any():
        raise ArithmeticError("Feasible policy ruled out")
    winner = optimum[:, :, 50].argmin(1)
    witnesses = []
    for i, length in enumerate(LENGTH):
        options = []
        for j, m in enumerate(EXTRA):
            indices = np.flatnonzero(feasible[i, j])
            if len(indices):
                k = indices[paid[i, j, indices].mean(-1).argmin()]
                options.append(
                    {
                        "extra": m,
                        "prior": float(ALPHA[k]),
                        "loss": paid[i, j, k].tolist(),
                        "passes": len(indices),
                    }
                )
        witnesses.append(
            {
                "length": length,
                "options": options,
                "rejectMixture": bool(reject[i]),
                "bestBalanced": EXTRA[winner[i]],
                "balancedCost": float(optimum[i, winner[i], 50]),
            }
        )
    doc = {
        "exists": exists.tolist(),
        "impossible": impossible.tolist(),
        "reject": reject.tolist(),
        "witnesses": witnesses,
        "balanced": optimum[:, :, 50].tolist(),
        "margin": violation.min(1).max(-1).tolist(),
    }
    return doc, {
        "price": price,
        "paid": paid,
        "optimum": optimum,
        "allowed": allowed,
        "feasible": feasible,
        "violation": violation,
    }


def report():
    source.prev.verify(last.DEST, LOCK)
    raw = {"alpha": ALPHA}
    with np.load(last.RAW) as v:
        caps = v["caps"].min((0, 1))
        previous = v["scores"]
        ref = v["bounds"]
        for n in old.SIZES:
            np.testing.assert_allclose(
                populations(n, 0), v["law" + str(n)], rtol=0, atol=1e-14
            )
    outcomes = []
    costs = []
    for m in EXTRA:
        rows = []
        limits = []
        for n in old.SIZES:
            joint = populations(n, m)
            scores, minimum, p, act = bound.frontier(joint, ALPHA)
            rows.append(scores)
            limits.append(minimum)
            key = f"m{m}_n{n}_"
            raw.update({key + "law": joint, key + "forecast": p, key + "inspect": act})
        outcomes.append(np.stack(rows))
        costs.append(np.stack(limits))
        print("checked", m, flush=True)
    scores = np.stack(outcomes)
    bounds = np.stack(costs)
    np.testing.assert_allclose(scores[0], previous, rtol=0, atol=1e-12)
    np.testing.assert_allclose(bounds[0], ref, rtol=0, atol=1e-12)
    loss = scores[..., 3].mean((1, 3))
    lower = bounds.mean((1, 3))
    np.testing.assert_allclose(
        loss[..., 0] * ALPHA + loss[..., 1] * (1 - ALPHA), lower, rtol=0, atol=1e-12
    )
    if (np.diff(lower, axis=0) > 1e-12).any():
        raise ArithmeticError("Free additional information increased Bayes risk")
    results, extra = decide(loss, lower, caps)
    raw.update(scores=scores, bounds=bounds, loss=loss, lower=lower, caps=caps, **extra)
    doc = dict(
        run=5687,
        source=LOCK,
        registration=REG,
        sizes=old.SIZES,
        rates=old.RATES,
        fields=bound.FIELDS,
        prices=old.cost.PRICES,
        extra=EXTRA,
        length=LENGTH,
        price=PRICE,
        caps=caps.tolist(),
        **results,
        axes={
            "scores": "extra size alpha currentPrice regime field before evidence charge",
            "bounds": "extra size alpha currentPrice",
            "loss": "extra alpha regime",
            "lower": "extra alpha",
            "paid": "length extra alpha regime",
            "feasible": "length extra alpha",
            "optimum": "length extra alpha",
            "violation": "length extra alpha",
            "margin": "length",
            "price": "length extra",
            "existAndImpossible": "length extra",
            "prefix": "m{extra}_n{size}_",
            "law": "regime observation label",
            "forecast": "alpha observation",
            "inspect": "alpha observation currentPrice",
            "observation": "flattened positive votes, old hits and recent hits (out of 4+m) in C order",
        },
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
            "sizes",
            "rates",
            "fields",
            "prices",
            "extra",
            "length",
            "price",
        ),
    )
