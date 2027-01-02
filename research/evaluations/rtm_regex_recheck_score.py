"""R5786. Execute both potential checks and charge only the selected interventions."""

import re

import numpy as np
import rtm_regex_recheck as plan
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "57dff7053e7fdcc137fe961371428883035978de"
SHA = "b36097c9bed4aac806fc73140bf7ac0647ce89106a20e1f998bfee45724484f5"
DEST = plan.DEST.with_name("rtm-autoresearch-5786-regex-recheck-score.json")
KEYS = (
    "run",
    "registration",
    "plan",
    "arms",
    "rules",
    "seeds",
    "weights",
    "horizons",
    "families",
)


def intervene(v, tool):
    output = np.empty_like(v["expected"])
    for row, j in enumerate(v["query"]):
        pattern, text = map(str, v["questions"][j])
        for branch, record in enumerate(v["reports"][row]):
            code = int(tool["modes"][record])
            output[row, branch] = int(
                re.search(pattern, text, plan.pred.regex.options(code)) is not None
            )
    # Identify the compatible report solely from the observed bit.
    consistent = output[:, :, None] == v["expected"][:, None, :]
    if not (consistent.sum(-1) == 1).all():
        raise ArithmeticError("Check does not identify a single report")
    selected = consistent.argmax(-1)
    return output, selected


def open_path(v, tool):
    rng = np.random.default_rng(578501)
    path = plan.m.new_schedule(rng, plan.m.N)
    x = plan.data.observe(rng, path[:, :31], tool["old"])
    past = rng.integers(8, size=len(x))
    other = (past + rng.integers(1, 8, size=len(x))) % 8
    order = rng.permutation(len(x))
    np.testing.assert_array_equal(x[order], v["x"])
    np.testing.assert_array_equal(np.column_stack([other, past])[order], v["reports"])
    return path, order


def evaluate(following, checks, decoded, prior, rate, costs, fee, horizons):
    if not np.array_equal(following[~checks][:, 0], following[~checks][:, 1]):
        raise ValueError("Unverified decisions depend on hidden reply")
    choice = np.take_along_axis(
        following, np.broadcast_to(decoded, following.shape), axis=-1
    )
    table = rate[:, None] * costs[0] + (1 - rate[:, None]) * costs[1]
    potential = table[np.arange(len(rate))[:, None], choice]
    expected = (1 - prior) * potential[..., 0] + prior * potential[..., 1]
    return expected + fee * checks / np.asarray(horizons)[:, None, None]


def report():
    v = plan.data.base.pred.locked(plan.DEST, SHA)
    tool = plan.data.base.pred.locked(plan.pred.regex.DEST, plan.pred.TOOL)
    target = plan.data.base.pred.locked(plan.conflict.score.DEST, plan.conflict.SHA)
    assert v["registration"] == plan.REG and tuple(v["arms"]) == plan.ARMS
    costs = target["costs"][..., 0]
    np.testing.assert_allclose(costs, v["policyCosts"], atol=1e-12, rtol=0)
    output, decoded = intervene(v, tool)
    path, order = open_path(v, tool)
    match = path[order, 31]
    rate = path[order, 32]
    loss = evaluate(
        v["following"],
        v["verify"],
        decoded,
        match,
        rate,
        costs,
        float(v["fee"]),
        v["horizons"],
    )
    unsort = np.argsort(order)
    original = loss[..., unsort]
    by_family = original.reshape(*original.shape[:-1], 4, plan.m.N).mean(-1)
    average = by_family.mean(-1)
    benefit = loss[..., :2, :] - loss[..., 2:3, :]
    blocks = benefit[..., unsort].reshape(*benefit.shape[:-1], 4, plan.m.N)
    se = np.sqrt(blocks.var(axis=-1, ddof=1).sum(-1) / plan.m.N) / 4
    gain = benefit.mean(-1)
    rates = v["verify"][..., 2, :].mean(-1)
    counts = int((output != v["expected"]).sum())
    passed = (gain[:, 0, 0, 2, :] >= 0.0001).all(-1) & (counts == 0)
    return (
        {
            "run": 5786,
            "registration": REG,
            "plan": SHA,
            "arms": plan.ARMS,
            "rules": plan.RULES,
            "seeds": plan.m.SEEDS,
            "weights": plan.WEIGHTS,
            "horizons": plan.conflict.HORIZONS,
            "families": plan.data.FAMILIES,
            "nativeCalls": output.size,
            "mismatch": counts,
            "meanLoss": average.tolist(),
            "gain": gain.tolist(),
            "checkRate": rates.tolist(),
            "passed": passed.tolist(),
            "forecast": (
                (rates[:, 0, 0, 0] < 0.1) & (rates[:, 0, 0, 2] >= 0.1)
            ).tolist(),
            "axes": "meanLoss=seed,estimator,prior,horizon,rule; gain=last axis [skip,always] minus selective; loss and byFamily add unshuffled history or family axis; output=shuffled history,potential report",
        },
        {
            "loss": original,
            "meanLoss": average,
            "gain": gain,
            "pairedSE": se,
            "byFamily": by_family,
            "checkRate": rates,
            "passed": passed,
            "order": order,
            "path": path,
            "output": output,
            "decoded": decoded,
            "costs": costs,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
