"""TOPSAIL. Independent trials of a calibration channel under unknown polarity."""

import json
import sys

import rtm_repair_memodaydory_caravel as c
import rtm_repair_memodaydory_trunnion as t
import torch
from rtm_repair_memodaydory_trunnion import f, g

PRIMARY = ("matrix", "population")
METHODS = (
    *PRIMARY,
    "nonlinear",
    "linear",
    "output",
    "mean",
    "remove",
    "reverse",
    "exact",
    "uniform",
)
FIELDS = (
    "beforeH",
    "beforeJ",
    "H",
    "J",
    "fixH",
    "loseH",
    "fixJ",
    "loseJ",
    "checks",
    "firstZ",
    "firstE",
    "secondZ",
    "secondE",
    "diffFirst",
    "diffAnswer",
    "winH",
    "lossH",
    "winJ",
    "lossJ",
)


def weights(net, params, counts):
    mem = g.memory(net, g.statistics(counts))
    out = {x: g.estimate(net, mem, params["matrix"], x) for x in c.VARIANTS}
    for k in ("nonlinear", "output", "mean"):
        out[k] = g.estimate(net, mem, params[k], k)
    out["linear"] = g.predict(None, counts, params["linear"], "linear")
    out["population"] = g.population(counts)
    out["uniform"] = torch.full_like(out["matrix"], 1 / 6)
    forward = g.estimate(net, mem, params["matrix"], "matrix", True)
    g.require((forward - out["matrix"]).abs().max() < 1e-9, "Sequential mismatch")
    return out


def shock(cases, level, draws):
    flipped = (draws < level).long()
    return c.Cases(
        cases.index,
        cases.cell,
        cases.probes ^ flipped[:, None, None],
        cases.target ^ flipped,
    )


def candidates(w, kind):
    plans = {}
    for level in t.LEVELS:
        h = level / 8
        plans[level] = {key: t.plan(w[key], kind, h) for key in METHODS}
        for key in PRIMARY:
            for channel in ("Z", "E", ""):
                plans[level][key + "_" + (channel or "stop")] = t.plan(
                    w[key], kind, h, channel
                )
        a, b = plans[level]["matrix"], plans[level]["exact"]
        g.require(
            all(x.equal(y) for x, y in zip(a, b)), "Changes to equivalent controls"
        )
    return plans


def comparisons(plans, level):
    group = plans[level].copy()
    for key in METHODS:
        group[key + "_blind"] = plans[0][key]
        group[key + "_half"] = plans[4][key]
    return group


def grade(plans, kind, level, truth, cases):
    jobs = comparisons(plans, level)
    control = c.responses(jobs["matrix"], kind, cases, False)
    out = {}
    for key, policy in jobs.items():
        scores = c.responses(policy, kind, cases, False)
        table = c.record(scores, control)
        summary = dict(zip(c.FIELDS, table.sum(0).tolist()))
        expected = t.expect(policy, truth, kind, level / 8)
        out[key] = {
            "sample": [summary[k] for k in FIELDS],
            "expected": expected.mean(0).tolist(),
        }
        if key.split("_")[0] in PRIMARY:
            out[key]["strata"] = c.breakdown(table, cases.cell)
        g.require(summary["n"] == 16 * len(truth), "Unexpected denominator")
    g.require(out["exact"]["sample"] == out["matrix"]["sample"], "Decisions")
    return out


@torch.no_grad()
def run(path, seed):
    family = g.families(seed, 512, 512)
    counts = g.history(g.collect(family, 64, seed * 100 + 64))
    w = weights(g.network(seed), c.trained(path, seed), counts)
    policies = {kind: candidates(w, kind) for kind in f.KINDS}
    cases = c.draws(family, seed)
    u = torch.randint(
        0,
        8,
        cases.target.shape,
        generator=torch.Generator().manual_seed(seed * 100 + 66),
    )
    rows = {}
    for level in t.LEVELS:
        events = shock(cases, level, u)
        rows[level] = {
            "flips": int((u < level).sum()),
            **{k: grade(policies[k], k, level, family, events) for k in f.KINDS},
        }
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {s: run(sys.argv[1], s) for s in t.SEEDS}
    print(
        json.dumps(
            {
                "sampleFields": FIELDS,
                "strataFields": c.FIELDS,
                "expectedFields": ["H", "J", "checks", "net"],
                "seedResults": result,
                "hazardDenominator": 8,
                "comparison": "matrix under correct hazard minus named method",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
