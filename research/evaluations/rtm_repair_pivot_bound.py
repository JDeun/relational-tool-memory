"""R6797. Descriptive gate ceiling with fixed pivot and direct reader actions."""

import numpy as np
import rtm_repair_ceiling_bound as ceiling
import rtm_repair_ceiling_verify as audit
import rtm_repair_pivot_data as src
import rtm_repair_pivot_decision as decision

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6797, "bound")
DIRECT = ("soft", "sharp", "hard", "conditional")
N = 48 * 16


def limits(votes, edge):
    """Input is off, internal and four direct actions, with arm axis at -5."""
    if (
        votes.shape[-5:] != (6, 48, 2, 2, 16)
        or edge.shape != (48, 2, 2, 16)
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError(
            "Expected six actions on each ticket, condition, population and path"
        )
    action = np.moveaxis(votes, (-5, -4), (-3, -2)).reshape(
        *votes.shape[:-5], 2, 2, 6, N
    )
    law = np.moveaxis(edge.astype(float), 0, 2).reshape(2, 2, 1, N)
    result = ceiling.limit(action[..., 1:2, :], action[..., 2:, :], law)
    optimistic = result["upper"].min(-1)
    edits = result["needed"].max(-1)
    fails = optimistic < ceiling.TARGET - ceiling.EPS
    return {
        **result,
        "optimistic": optimistic,
        "edits": edits,
        "fails": fails,
        "infeasible": edits > N,
        "reject": fails.any((-1, -2)),
    }


def bound(sign, edge):
    if sign.shape != (2, 13, 48, 2, 2, 16) or not np.isin(sign, (-1, 0, 1)).all():
        raise ValueError("Incomplete pivot decisions")
    np.testing.assert_array_equal(
        sign[:, src.ARMS.index("internal")], sign[:, src.ARMS.index("restored")]
    )
    index = [src.ARMS.index(k) for k in ("off", "internal", *DIRECT)]
    votes = sign[:, index]
    result = limits(votes, edge)
    verify = np.empty_like(result["upper"])
    for m, c, g, r in np.ndindex(verify.shape):
        rows = votes[m, :, :, c, g]
        verify[m, c, g, r] = audit.boundary(
            rows[0], rows[1], rows[r + 2], edge[:, c, g], result["needed"][m, c, g, r]
        )[0]
    np.testing.assert_allclose(verify, result["upper"], rtol=0, atol=ceiling.EPS)
    count = (votes[:, 1] != votes[:, 5]).sum((1, 4))
    np.testing.assert_array_equal(count / N, result["disagree"][..., -1])
    return {
        **result,
        "upperError": abs(verify - result["upper"]),
        "disagreeConditional": count / N,
        "conditionalCount": count,
    }


def report():
    score = io.load(src.file(6795, "score"), PINS[6795])
    ruling = io.load(src.file(6796, "decision"), PINS[6796])
    sign, edge = score["sign"], score["edge"]
    if decision.DIRECT != DIRECT or decision.COMPARISONS[-4:] != DIRECT:
        raise ValueError("Direct arm order changed")
    result = bound(sign, edge)
    rate = 0.61375 + 0.21375 * (sign * edge.astype(float)).mean((2, 5))
    for source in (score, ruling):
        np.testing.assert_allclose(source["rate"], rate, atol=ceiling.EPS, rtol=0)
    lead = decision.differences(rate)
    np.testing.assert_allclose(ruling["lead"], lead, atol=ceiling.EPS, rtol=0)
    if (lead[..., -4:] > result["upper"] + ceiling.EPS).any():
        raise ValueError("Gate ceiling below the observed always-on advantage")

    # R6790 summarized eight wordings. Retain that context and recompute its
    # old readers on exactly the one wording used here, preserving both seeds.
    full = io.load(ceiling.DEST, PINS[6788])
    prior = io.load(ceiling.file(6790, "decision"), PINS[6790])
    original = io.load(ceiling.new.file(6779, "freeze"), PINS[6779])["sign"]
    if original.shape != (2, 2, 7, 8, 2, 48, 4, 2, 16):
        raise ValueError("Unexpected prior reader layout")
    first = limits(original[:, :, :6, 0, 0, :, :2], edge)
    tangent = ceiling.DIRECT.index("tangent")
    np.testing.assert_allclose(
        prior["optimistic"], full["upper"].min(-1), atol=ceiling.EPS, rtol=0
    )
    np.testing.assert_array_equal(prior["edits"], full["needed"].max(-1))
    result.update(
        priorFirstOptimistic=first["optimistic"],
        priorFirstEdits=first["edits"],
        priorFirstDisagree=first["disagree"][..., tangent],
        priorAllOptimistic=prior["optimistic"][1],
        priorAllEdits=prior["edits"][1],
        priorAllDisagree=full["disagree"][1, ..., tangent],
    )
    return {
        "run": 6797,
        "registration": REG,
        "sources": [PINS[n] for n in (6779, 6788, 6790, 6795, 6796)],
        "models": src.MODELS,
        "direct": DIRECT,
        "priorDirect": ceiling.DIRECT,
        "cases": N,
        "priorAllCases": ceiling.N,
        "target": ceiling.TARGET,
        "layout": (
            "Additional descriptive diagnostic after R6796. Model, condition, "
            "population and direct reader. For each fixed opponent allow a separate "
            "oracle gate shared with internal. Optimistic takes the minimum ceiling, "
            "edits the maximum necessary count. Neither guarantees a jointly "
            "achievable policy. Cases plus one denotes infeasibility. Conditional "
            "disagreement compares signed pivot actions, including ties. Prior arrays "
            "add a seed after model and compare the previous tangent approximation "
            "on R6779, first wording only or all eight as in R6790. Prompts and paths "
            "are reused, and the reader families differ."
        ),
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
