"""Predeclared independent replication of four live archive policies."""

import json

from rtm_repair_memodaydory_seafieldtern import a, batch, m

SEEDS = range(292101001, 292101009)


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    models = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, models[1]) for i in range(8)]
    for k in range(8):
        assert sum(g[k]["corrupt"] for g in reports) == 4
        assert len({(g[k]["kind"], g[k]["interrupt"]) for g in reports}) == 8
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
