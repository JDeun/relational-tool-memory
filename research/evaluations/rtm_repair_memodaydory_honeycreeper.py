"""HONEYCREEPER. Estimate a broken channel from ordinary reports on separate devices."""

import json

import rtm_repair_memodaydory_spadebill as b
import torch

SEEDS = range(22101301, 22101313)
N = 4096


def products(data):
    def pair(v):
        x = v.prod(-1)
        return x * x.roll(1, 1)

    return pair(data.old), pair(data.current)


def estimate(data, training):
    past, now = products(data)
    a = float((-3 * past.mean()).clamp(0.01, 0.99))
    c = float((-3 * now.mean()).clamp(0.01, 0.99))
    redraw = float(((3 - 9 * (past * now).mean() / (a * c)) / 2).clamp(0, 1))
    return b.Params(a**0.5, c**0.5, training.redraw), b.Params(a**0.5, c**0.5, redraw)


def run_policy(obs, ask, truth, p, stop):
    plan = b.tree(p)
    if stop:
        plan = b.Tree(
            torch.full_like(plan.first, -1),
            torch.full_like(plan.second, -1),
            plan.value,
        )
    log = b.collect(obs, ask, plan)
    w = b.posterior(log, p)
    ref = b.direct(log, p)
    err = float((w - ref).abs().max())
    assert err < 1e-10 and torch.equal(b.sign(w), b.sign(ref))
    return {**b.grade(w, log, truth), "max_error": err}


def one(seed):
    train = b.fit(b.world(seed + 100000, N, b.Law(), True))
    rows = {}
    for j, (label, law) in enumerate(b.LAWS.items()):
        # Only observations are delivered to the estimator.
        base, all_terms = estimate(b.world(seed + 110000 + 1000 * j, N, law)[0], train)
        oracle = b.parameters(law)
        params = {"frozen": train, "channels": base, "four": all_terms, "known": oracle}
        episode = b.world(seed + 120000 + 1000 * j, N, law)
        results = {}
        for name, p in params.items():
            for skip in (False, True):
                if name == "known" and skip:
                    continue
                results[name + ("_skip" if skip else "")] = run_policy(
                    *episode, p, skip
                )
        rows[label] = {
            "params": {k: p._asdict() for k, p in params.items()},
            "arms": results,
        }
    return {"seed": seed, "rows": rows}


def summarize(wires, label):
    rows = [w["rows"][label] for w in wires]
    arms = b.total([r["arms"] for r in rows])

    def difference(before, after):
        diff = [row["arms"][after]["net"] - row["arms"][before]["net"] for row in rows]
        return {
            "delta": sum(diff),
            "min_leave": sum(diff) - max(diff),
            "wins": sum(x > 0 for x in diff),
        }

    errors = {}
    for k in ("frozen", "channels", "four"):
        errors[k] = {
            f: sum(abs(r["params"][k][f] - r["params"]["known"][f]) for r in rows)
            / len(rows)
            for f in b.Params._fields
        }
    changes = {
        "channels": {k: difference(k, "channels") for k in ("frozen", "channels_skip")},
        "four": {k: difference(k, "four") for k in ("frozen", "channels", "four_skip")},
    }
    passed = {
        k: all(v["min_leave"] > 0 for v in d.values()) for k, d in changes.items()
    }
    return {"arms": arms, "mae": errors, "gains": changes, "passed": passed}


def study(seeds=SEEDS):
    wires = [one(seed) for seed in seeds]
    return {
        "wires": wires,
        "calibration": N,
        "unlabeled": N,
        "evaluation": N,
        "summary": {k: summarize(wires, k) for k in b.LAWS},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
