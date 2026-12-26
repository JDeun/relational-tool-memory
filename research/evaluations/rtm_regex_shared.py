"""R5787. One check of an old report leaves two current probes on decision one."""

import re

import numpy as np
import rtm_regex_recheck as plan
from rtm_carry_online_budget_confirmation_source_frontier import store_results

regex = plan.pred.regex
data = plan.data
REG = "4da5379e28a69abfed21138e52bffe84b61c6b00"
DEST = plan.DEST.with_name("rtm-autoresearch-5787-regex-shared.json")
RULES = (*plan.RULES, "ignoreBudgetChange")
KEYS = (
    "run",
    "registration",
    "tool",
    "source",
    "arms",
    "seeds",
    "weights",
    "rules",
    "horizons",
    "fee",
)


def question(j, word):
    pattern, text = regex.probe(j, True)
    return (
        pattern.replace("Orchid", word),
        text.replace("Orchid", word).replace("orchid", word.lower()),
    )


def current(tool):
    table = tool["signatures"].astype(int)
    lookup = {tuple(row[:4]): i for i, row in enumerate(table)}
    result = np.empty((3, 8, 8, 8))
    queries = np.full((3, 8, 8, 2), -1)
    replies = queries.copy()

    def run(code, j):
        pattern, text = question(j, "Comet")
        return int(re.search(pattern, text, regex.options(code)) is not None)

    for a, rate in enumerate(regex.planner.RATES):
        for past, observed in enumerate(tool["old"]):
            index = lookup[tuple(observed)]
            counts = tuple(
                int(7 * rate / (1 - rate)) if i == index else 1 for i in range(8)
            )
            choose = regex.planner.policy(table, table, counts, "target")
            for k, code in enumerate(tool["modes"]):
                key = (a, past, k)
                ledger, p, _, restored = regex.consult(
                    table,
                    counts,
                    lambda state, b, fn=choose: fn(state, b - 1),
                    lambda j, m=code: run(m, j),
                )
                np.testing.assert_array_equal(p, restored)
                result[key] = p
                queries[key][: len(ledger)] = list(ledger)
                replies[key][: len(ledger)] = list(ledger.values())
    return {
        "queries": queries,
        "replies": replies,
        "posterior": result,
        "forecast": result @ table,
        "signatures": table,
        "fee": np.array(0.02),
    }


def histories(codes):
    rng = np.random.default_rng(578701)
    x = data.observe(rng, plan.m.new_schedule(rng, plan.m.N)[:, :31], codes)
    past = rng.integers(8, size=len(x))
    other = (past + rng.integers(1, 8, size=len(x))) % 8
    order = rng.permutation(len(x))
    reports = np.column_stack([other, past])[order]
    difference = (codes[other] != codes[past])[order]
    assert difference.any(-1).all()
    question = difference.argmax(-1)
    return x[order], reports, question, codes[reports][np.arange(len(x)), :, question]


def choose(est, c2, c3):
    original = plan.plan(est, c3)
    p = original["prior"]
    v = est[..., None, :, 1:]
    penalty = plan.conflict.risk(v, c2) - plan.conflict.risk(v, c3)
    if penalty.min() < -1e-12:
        raise ArithmeticError("Additional probe increased the optimal risk")
    opportunity = (1 - p) * penalty[..., 0] + p * penalty[..., 1]
    value = (
        original["gain"][..., None, :] * np.array(plan.conflict.HORIZONS)[:, None]
        - opportunity[..., None, :]
    )
    use = value > plan.conflict.FEE + 1e-12
    check = np.concatenate(
        [
            original["verify"][..., :2, :],
            use[..., None, :],
            original["verify"][..., 2:, :],
        ],
        axis=4,
    )
    full = np.concatenate(
        [
            original["following"][..., :2, :, :],
            original["following"][..., 2:, :, :].repeat(2, axis=4),
        ],
        axis=4,
    )
    later = np.where(check[..., None], full[:, :, :, :, 1:2], full[:, :, :, :, 0:1])
    first = np.where(
        check[..., None], data.select(est[..., 1:], c2)[:, :, None, None, None], later
    )
    return {
        "first": first.astype(np.int8),
        "later": later.astype(np.int8),
        "verify": check,
        "opportunity": opportunity,
        "value": value,
        "prior": p,
    }


def report():
    dev = data.base.pred.locked(regex.DEST, plan.pred.TOOL)
    learned = data.base.pred.locked(plan.m.DEST, plan.pred.source.HASH)
    previous = data.base.pred.locked(
        plan.DEST, "b36097c9bed4aac806fc73140bf7ac0647ce89106a20e1f998bfee45724484f5"
    )
    x, reports, q, expected = histories(dev["old"])
    assert not plan.m.exp.unique_rows(x) & plan.m.exp.unique_rows(previous["x"])
    small = current(dev)
    c2 = plan.pred.costs(small)
    c3 = plan.pred.costs(dev)
    est = plan.estimates(x, learned)
    actions = choose(est, c2, c3)
    assert np.all(actions["verify"][..., 2, :] <= actions["verify"][..., 3, :])
    return (
        {
            "run": 5787,
            "registration": REG,
            "tool": plan.pred.TOOL,
            "source": plan.pred.source.HASH,
            "arms": plan.ARMS,
            "seeds": plan.m.SEEDS,
            "weights": plan.WEIGHTS,
            "rules": RULES,
            "horizons": plan.conflict.HORIZONS,
            "fee": plan.conflict.FEE,
            "historyCalls": 0,
            "currentCalls": (small["queries"] >= 0).sum(axis=(1, 2, 3)).tolist(),
            "counts": actions["verify"][:, 0, 0, :, 2, :].sum(-1).tolist(),
            "axes": "verify=seed,estimator,weight,horizon,rule,history; first / later add response branch; queries=two-probe policy,old,current,step",
        },
        {
            **actions,
            **{k: a for k, a in small.items() if k != "fee"},
            "x": x,
            "estimates": est,
            "reports": reports,
            "query": q,
            "expected": expected,
            "c2": c2,
            "c3": c3,
            "questions": np.array([question(i, "Cobalt") for i in range(4)]),
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
