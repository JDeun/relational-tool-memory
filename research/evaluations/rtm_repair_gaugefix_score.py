"""R7091. Score latent orientation, stored signs, function, and executable action."""

import numpy as np
import rtm_repair_gaugefix_policy as src
from rtm_repair_casewrite_score import CORRUPTION
from rtm_repair_pairaudit_policy import SIGNS
from rtm_repair_unique_score import DIRECT

io, PINS = src.io, src.PINS
DEST = src.file(7091, "score")
COMMIT = "356e5e0e2c3f07f22d3099125bbacd7f68b615a7"
LOCK = "34b3aa1041b8d28674e465fca7ae69805b8c668ecb578e5621347527cef0930f"


def scenarios():
    d, a, f, i, j, k = np.indices((2, 2, 4, 2, 2, 2)).reshape(6, -1)
    mass = np.array([2, 2, 1, 1])[f] / 12
    prior = np.where(d == a, 0.86, 0.14)
    err = CORRUPTION[:, None]
    replay = np.where(d == i, 1 - err, err) * np.where(d == j, 1 - err, err)
    current = np.where(d == k, 1 - err, err)
    prob = (mass * prior) * replay[:, None, :] * current[None, :, :]
    np.testing.assert_allclose(prob.sum(-1), 1, rtol=0, atol=1e-12)
    return (d, a, f, i, j, k), prob


def evaluate(plan, choice, index):
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid choices")
    if plan.shape != (8, 2, 4, 2, 2, 2, 2, 3) or not np.isin(plan, (-1, 1)).all():
        raise ValueError("Incomplete interventions")
    (d, a, f, i, j, k), prob = scenarios()
    identity = np.empty((8, 5, 5, 2, 3))
    semantic = np.empty((5, 5, 2, 2, 15, 256))
    action = np.empty_like(semantic)
    for g in range(8):
        rows = np.flatnonzero(index[:, 0] == g)
        if len(rows) != 32:
            raise ValueError("Incomplete group")
        target = 1 - 2 * index[rows, 2]
        decisions = plan[g, a, f, i, j, k]
        orientation = decisions[..., 0] * (1 - 2 * d[:, None])
        corrected = decisions[..., 1:] * SIGNS[f, None]
        match = (corrected[:, :, None, :] == SIGNS).all(-1)
        if not (match.sum(-1) == 1).all():
            raise ValueError("Missing counterfactual labels")
        exact = match[:, :, 0]
        ok = orientation == 1
        identity[g] = np.einsum(
            "ptn,nsm->ptsm", prob, np.stack([ok, exact, ok & exact], -1), optimize=True
        )
        for dest, key in ((semantic, match), (action, match * orientation[..., None])):
            kernel = np.einsum("ptn,nsk->ptsk", prob, key, optimize=True)
            vote = np.einsum(
                "pqsk,bkmt->pqsbmt", kernel, choice[..., rows], optimize=True
            )
            dest[..., rows] = 0.5 + 0.5 * vote * target
    np.testing.assert_allclose(
        identity, np.broadcast_to(identity[0], identity.shape), atol=1e-12, rtol=0
    )
    odd = (choice[:, [1, 0, 3, 2]] == -choice).all((1, 3))
    return {"identity": identity[0], "semantic": semantic, "action": action, "odd": odd}


def compare(result, index, passed):
    sem = result["semantic"][0, 0]
    use = result["action"][0, 0]

    def gap(rows):
        first = sem[..., rows].mean(-1)
        second = use[..., rows].mean(-1)
        return np.column_stack(
            (
                first[1, :, 9] - first[0, :, 9],
                second[1, :, 9] - second[0, :, 9],
                second[1, :, 9] - second[1][:, DIRECT].max(-1),
            )
        )

    delta = gap(np.ones(len(index), bool))
    leave = np.stack([gap(index[:, 0] != g) for g in range(8)])
    accepted = passed[:, None] & (delta >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    return {
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7090] != LOCK:
        raise ValueError("Policy changed")
    data = io.load(src.prev.DEST, PINS[7081])
    fixed = io.load(src.prev.file(7084, "policy"), PINS[7084])
    policy = io.load(src.DEST, LOCK)
    result = evaluate(policy["plan"], fixed["choice"], data["index"])
    return {
        "run": 7091,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7084, 7090)],
        "commit": COMMIT,
        "freeze": LOCK,
        "strategies": src.STRATEGIES,
        "layout": "Past check error, independent diagnosis error, strategy. Identity ends with orientation, both labels, joint. Semantic and action end with model, reader, ticket. Odd checks sign equivariance on all four label assignments. Delta columns are gains in function and action selection, then action advantage over best direct reader.",
    }, {
        **result,
        "error": CORRUPTION,
        **compare(result, data["index"], fixed["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
