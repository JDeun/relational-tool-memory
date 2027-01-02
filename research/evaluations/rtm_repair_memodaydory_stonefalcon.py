"""Fix where to spend two intervention tokens before fresh transfer."""

import json
from itertools import product

import rtm_repair_memodaydory_mountainwren as f


def trial(order):
    results = []
    for log in f.logs(order):
        table = [f.masses(log, k) for k in f.RATES]
        pooled = f.plus(table)
        row = [f.score(pooled, f.decisions(pooled))]
        for dist in table:
            row.extend(
                f.score(dist, f.decisions(model)) for model in (pooled, table[1], dist)
            )
        results.append(row)
    z = [f.plus(x) for x in zip(*results, strict=True)]
    assert z[0][-1] == 16 * 32 * 32768**4
    vals = list(map(f.fractions, z))
    cond = {
        k: dict(
            zip(("mix", "fixed", "informed"), vals[1 + 3 * i : 4 + 3 * i], strict=True)
        )
        for i, k in enumerate(f.RATES)
    }
    assert all(
        t["informed"][j] >= max(t["mix"][j], t["fixed"][j])
        for t in cond.values()
        for j in (0, 2)
    )
    return {"order": order, "mix": vals[0], "rates": cond}


def study():
    rows = [trial(pair) for pair in product(("VN", "CN"), ("VN", "NV", "CN", "NC"))]
    best = max(rows, key=lambda r: (r["mix"][0], r["mix"][2]))
    return {"none": trial(("NN", "NN")), "best": best["order"], "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
