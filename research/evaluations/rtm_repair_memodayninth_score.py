"""R9136. Test the value of one more real read under the registered cost."""

import numpy as np
import rtm_repair_memodayninth_data as data
import rtm_repair_memodayreflect_data as source
from rtm_repair_memodayreflect_fit import labels


def prior_risk(table, plan):
    weights = table["likelihood"].mean(1)
    p = table["posterior"]
    risk = np.minimum(p, 1 - p).sum(1)
    ask = plan["choice"] >= 0
    reduction = np.where(
        ask, np.take_along_axis(plan["gain"], plan["choice"], axis=1), 0.0
    )
    risks = risk[:, None] - np.column_stack([np.zeros(256), reduction])
    paid = np.column_stack([np.zeros(256), ask])
    return np.stack([weights @ risks, weights @ paid, weights @ (risks + 0.5 * paid)])


def grade(obs, ref, truth):
    actual = (ref["direction"][0, :, :, None] > 0) == truth
    clean = (ref["pred"][0, [0, 7, 6]] == actual).reshape(3, 2, 32, 8).sum((1, 3))
    miss = obs["change"][..., None, :] != obs["decision"]
    errors = miss.sum(-1)
    hits = np.where(miss[..., None, :], 16 - clean, clean).sum(-1)
    cost = errors + 0.5 * (obs["calls"] - 8)
    comparisons = np.stack(
        [
            cost[..., 0] - cost[..., 4],
            cost[..., 1] - cost[..., 4],
            errors[..., 2] - errors[..., 1],
            hits[..., 4, 0] - hits[..., 0, 0],
        ],
        axis=-1,
    )
    main = comparisons[:, :3].mean((1, 2))
    point = main.mean(0)
    draw = np.random.default_rng(913605).integers(16, size=(4096, 16))
    ci = np.quantile(main[draw].mean(1), [0.025, 0.975], axis=0).T
    rate = (obs["calls"][:, :3, :, -1] - 8).mean()
    passed = (point >= [0.05, 0.05, 0.05, 2]) & (ci[:, 0] > 0)
    return {
        "errors": errors,
        "hits": hits,
        "cost": cost,
        "point": point,
        "ci": ci,
        "rate": np.array(rate),
        "selective": np.asarray(passed[0] and passed[1] and rate <= 0.75),
        "targeted": np.asarray(passed[2]),
        "action": np.asarray(passed[3]),
    }


def report():
    value = grade(data.read(9135), source.read(9121), labels())
    value["prior"] = prior_risk(data.table.read(9128), data.read(9134))
    return {
        "run": 9136,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9128, 9134, 9135)],
        "seed": 913605,
        "arms": data.ARMS,
        "layout": "Hits by internal, direct 17, direct 16. Prior rows errors, extra call probability, loss at 0.5. Empirical primary contrasts: cost saved vs stopping and vs always best, error reduction vs closest to half, internal hits over stopping. First three regimes equally weighted; double reversals separate.",
    }, value


if __name__ == "__main__":
    data.io.save(data.file(9136, "score"), *report())
