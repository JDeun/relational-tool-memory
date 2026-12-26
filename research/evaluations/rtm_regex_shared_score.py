"""R5788. Charge a historical recheck to the same first-decision probe budget."""

import numpy as np
import rtm_regex_recheck_score as previous
import rtm_regex_shared as shared
from rtm_carry_online_budget_confirmation_source_frontier import store_results

plan = shared.plan
REG = "a44d86f1d6f2eb0d9918455dda40aef04cb52fad"
SHA = "c41bfbdf8502828b2eab633c8459757db3d7f6eb4f68a3f76467f5d3bde0c440"
DEST = shared.DEST.with_name("rtm-autoresearch-5788-regex-shared-score.json")
KEYS = (
    "run",
    "registration",
    "plan",
    "arms",
    "seeds",
    "weights",
    "rules",
    "horizons",
    "families",
)


def open_path(v, tool):
    rng = np.random.default_rng(578701)
    path = plan.m.new_schedule(rng, plan.m.N)
    x = plan.data.observe(rng, path[:, :31], tool["old"])
    past = rng.integers(8, size=len(x))
    other = (past + rng.integers(1, 8, size=len(x))) % 8
    order = rng.permutation(len(x))
    np.testing.assert_array_equal(x[order], v["x"])
    np.testing.assert_array_equal(np.column_stack([other, past])[order], v["reports"])
    return path, order


def charge(v, decoded, prior, rate, c2, c3):
    first, later, check = v["first"], v["later"], v["verify"]
    np.testing.assert_array_equal(first[~check], later[~check])
    shared = previous.evaluate(
        later, check, decoded, prior, rate, c3, float(v["fee"]), v["horizons"]
    )

    def risks(actions, costs):
        p = np.take_along_axis(
            actions, np.broadcast_to(decoded, actions.shape), axis=-1
        )
        t = rate[:, None] * costs[0] + (1 - rate[:, None]) * costs[1]
        scores = t[np.arange(len(rate))[:, None], p]
        return scores[..., 0] * (1 - prior) + scores[..., 1] * prior

    correction = risks(first, c2) - risks(later, c3)
    return shared + np.where(check, correction, 0.0) / v["horizons"][:, None, None]


def report():
    v = plan.data.base.pred.locked(shared.DEST, SHA)
    dev = plan.data.base.pred.locked(shared.regex.DEST, plan.pred.TOOL)
    target = plan.data.base.pred.locked(plan.conflict.score.DEST, plan.conflict.SHA)
    assert v["registration"] == shared.REG and tuple(v["rules"]) == shared.RULES
    output, decoded = previous.intervene(v, dev)
    errors = int((output != v["expected"]).sum())
    path, order = open_path(v, dev)
    c2, raw = plan.conflict.score.group_costs(v, target["truth"])
    c2 = c2[..., 0]
    c3 = target["costs"][..., 0]
    np.testing.assert_allclose(c2, v["c2"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(c3, v["c3"], rtol=0, atol=1e-12)
    assert raw[..., 1].max() <= 2 and target["perPair"][..., 1].max() <= 3
    cost = charge(v, decoded, path[order, 31], path[order, 32], c2, c3)
    loss = cost[..., np.argsort(order)]
    blocks = loss.reshape(*loss.shape[:-1], 4, plan.m.N)
    family = blocks.mean(-1)
    means = family.mean(-1)
    rates = v["verify"].mean(-1)
    delta = blocks[..., [0, 1, 3], :, :] - blocks[..., 2:3, :, :]
    gain = delta.mean(axis=(-1, -2))
    se = np.sqrt(delta.var(axis=-1, ddof=1).sum(-1) / plan.m.N) / 4
    passed = (gain[:, 0, 0, 2, :2] >= 0.0001).all(-1) & (errors == 0)
    return (
        {
            "run": 5788,
            "registration": REG,
            "plan": SHA,
            "arms": plan.ARMS,
            "seeds": plan.m.SEEDS,
            "weights": plan.WEIGHTS,
            "rules": shared.RULES,
            "horizons": plan.conflict.HORIZONS,
            "families": plan.data.FAMILIES,
            "nativeCalls": output.size,
            "mismatch": errors,
            "pass": passed.tolist(),
            "meanLoss": means.tolist(),
            "checkRate": rates.tolist(),
            "prediction": bool(rates[:, 0, 0, 2, 2].mean() < 0.1291),
            "equalLower": (means[:, 0, 1, 2, 2] < means[:, 0, 0, 2, 2]).tolist(),
            "axes": "meanLoss=seed,estimator,prior,horizon,rule; loss appends unshuffled history; gain=last axis [skip,always,ignoreBudgetChange] minus selective; output=shuffled history,report",
        },
        {
            "loss": loss,
            "meanLoss": means,
            "gain": gain,
            "pairedSE": se,
            "byFamily": family,
            "checkRate": rates,
            "passed": passed,
            "order": order,
            "path": path,
            "output": output,
            "decoded": decoded,
            "c2": c2,
            "c3": c3,
            "perPairTwo": raw,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
