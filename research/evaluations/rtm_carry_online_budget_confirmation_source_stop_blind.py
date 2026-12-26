"""R5699. Paired-world lower bound with identical independent archive data."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_guard as guard

cohort, check, source, old = guard.cohort, guard.check, guard.source, guard.old
trial = cohort.trial
REG = "23632a902925fdfed2e005ad92c9c31221e0553c"
LOCK = "a253580d0980a5ed4d6ce0ea331eeed9cd207e0923a0f4dc54bcd8ce05006cb7"
DEST = check.ROOT / "rtm-autoresearch-5699-confirmation-source-stop_blind.json"
RAW = DEST.with_suffix(".npz")
LAWS = (cohort.RATES[: cohort.SPLIT], cohort.RATES[cohort.SPLIT :], guard.RATES)
GRIDS = (cohort.THETA, cohort.THETA, guard.THETA)
FIELDS = (
    "blind",
    "given",
    "priceOfUncertainty",
    "guard",
    "recent",
    "fixed",
    "guardRoom",
    "recentRoom",
    "fixedRoom",
)
GATES = ("directionNeeded", "guardRoom", "recentRoom", "fixedRoom")


def oracle(q, r, weights=None):
    # The old and new hit counts form a sufficient statistic for the history.
    # This policy knows the distribution of q, never its actual realization.
    q = np.asarray(q)
    if not (0 <= r <= 1):
        raise ValueError("Invalid reversal probability")
    w = np.ones(len(q)) / len(q) if weights is None else np.asarray(weights)
    points = trial.support(q, w)
    prior = np.array([1 - r, r])
    points[:, 2] = np.outer(prior, w).ravel()
    stop, hit, root, detail = trial.terminal(points)
    value, action, _ = trial.solve(stop, hit)
    back = np.einsum("lij,ij->l", value[:, 0, :, :5], root)
    # Score under both regimes without using a hidden regime for decisions.
    by_rate = trial.conditional(detail, q)[..., 3].mean((2, 3))
    mass = trial.forward(action, q)[..., trial.MASK]
    paid = (mass @ cohort.D.astype(float)) * old.COST[:, None, None]
    risk = np.einsum("lrqh,hq->lrq", mass, by_rate, optimize=True) + paid
    costs = risk @ w
    discrepancy = abs(costs @ prior - back).max()
    if discrepancy > 1e-10:
        raise ArithmeticError("Forward/backward disagreement")
    return back, costs, discrepancy, action


def evaluate(q, theta):
    theta = np.asarray(theta)
    if theta.ndim != 1 or not len(theta) or not ((theta >= 0) & (theta <= 1)).all():
        raise ValueError("Missing prevalence pair")
    ps = np.r_[0.5, theta, 1 - theta]
    data = [oracle(q, p) for p in ps]
    back, cost, err, action = (np.stack(x) for x in zip(*data, strict=True))
    n = len(theta)
    known = np.stack((back[1 : n + 1], back[n + 1 :]))
    mix = np.column_stack((1 - theta, theta))
    blind = np.stack((mix @ cost[0].T, mix[:, ::-1] @ cost[0].T))
    np.testing.assert_allclose(
        blind.mean(0), np.broadcast_to(back[0], (n, 4)), rtol=0, atol=1e-10
    )
    symmetry = abs(known[0] - known[1]).max()
    if symmetry > 1e-10 or not (blind >= known - 1e-10).all():
        raise ArithmeticError("Invalid oracle or broken symmetry")
    return {
        "priors": ps,
        "backward": back,
        "conditional": cost,
        "error": err,
        "action": action,
        "known": known,
        "blind": blind,
        "symmetry": symmetry,
        "regret": blind - known,
    }


def assess(paired, x):
    # Primary comparison is an average over lengths and matched/opposite
    # contexts with the same past prevalence. Reverse the index of the
    # opposite-context results because R5698 indexed *current* prevalence.
    pair = np.stack((x[:, :, 0], x[:, :, 1, ::-1]), 2)
    optimum = paired["known"].mean(-1)
    floor = paired["blind"].mean((0, 2))
    if (pair < optimum[None, None, :, :, None] - 1e-10).any():
        raise ArithmeticError("Scored below the informed Bayes optimum")
    avg = pair.mean(2)
    if (avg < floor[None, None, :, None] - 1e-10).any():
        raise ArithmeticError("Scored below the two-world lower bound")
    blind = floor.mean()
    given = optimum.mean()
    head = np.array([blind, given, blind - given])
    scores = avg.mean(2)[..., [0, 3, 1]]
    room = scores - blind
    summary = np.concatenate((np.broadcast_to(head, scores.shape), scores, room), -1)
    # The R5698 joint targets require at least .001 gain in the matching
    # world, allowing at most .001 loss per setting in the other. Thus their
    # average ceiling is the fixed comparator's average over both worlds.
    gates = np.stack(
        (
            summary[..., 2] >= 0.001,
            room[..., 0] > 0,
            room[..., 1] > 0.0001,
            room[..., 2] > 0,
        ),
        -1,
    )
    return pair, summary, gates


def report():
    source.prev.verify(guard.DEST, LOCK)
    raw = {}
    summaries = []
    gates = []
    with np.load(guard.RAW) as f:
        for i, (q, theta) in enumerate(zip(LAWS, GRIDS, strict=True)):
            np.testing.assert_allclose(theta, 1 - theta[::-1], rtol=0, atol=1e-14)
            v = evaluate(q, theta)
            pair, stats, gate = assess(v, f[f"values{i}"])
            v["pairs"] = pair
            v["rates"] = q
            v["theta"] = theta
            raw.update({k + str(i): x for k, x in v.items()})
            summaries.append(stats)
            gates.append(gate)
    raw["summary"] = np.stack(summaries)
    raw["point"] = np.stack(gates)
    doc = {
        "run": 5699,
        "registration": REG,
        "source": LOCK,
        "fields": FIELDS,
        "gates": GATES,
        "names": old.NAMES,
        "seeds": guard.frozen.fit.SEEDS,
        "arms": guard.ARMS,
        "length": cohort.tool.LENGTH,
        "summary": raw["summary"].tolist(),
        "point": raw["point"].tolist(),
        "maxError": max(float(raw["error" + str(i)].max()) for i in range(3)),
        "maxSymmetry": max(float(raw["symmetry" + str(i)]) for i in range(3)),
        "axes": {
            "summary": "law backbone seed field",
            "point": "law backbone seed gate",
            "suffix": "0 1 2 as in R5698",
            "pairs": "backbone seed match/opposite archive prevalence guard arm",
            "known": "match/opposite archive prevalence length",
            "blind": "same with prior 0.5",
            "regret": "blind minus known",
            "priors": "0.5 then archive prevalences then complements",
            "backward": "prior length",
            "conditional": "prior length stay/reverse",
            "action": "prior length depth old hits recent hits",
        },
    }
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
            "fields",
            "gates",
            "arms",
            "names",
            "seeds",
            "length",
        ),
    )
