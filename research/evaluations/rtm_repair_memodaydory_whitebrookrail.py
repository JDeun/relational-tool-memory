"""Price public departures during selection as well as readout."""

import json

import rtm_repair_memodaydory_meadowcreekwren as a
import rtm_repair_memodaydory_sandbarfinch as m

SEEDS = range(179101001, 179101005)


def train(seed, trained, n=1024):
    tab = m.compile_table(trained[1][2])
    rules = {
        "neutral": m.policy(tab),
        "simple": m.policy(tab, kind="independent"),
        "version": a.j.v.selector,
        "random": "random",
    }
    data = {k: a.sample(seed, trained, n, rule) for k, rule in rules.items()}
    cap = 0.98 * a.risk(data["random"], 0)
    params = {k: a.fit(sample, cap) for k, sample in data.items()}
    weighted = m.policy(tab, params["neutral"][0])
    params["memory"] = a.fit(a.sample(seed, trained, n, weighted), cap)
    return [cap, params], dict(memory=weighted, **rules)


def batch(seed):
    trained = a.c.fit(seed)
    params, rules = train(seed, trained)
    return [
        params,
        [a.trial(seed + 100 * k, k, trained, params, policies=rules) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
