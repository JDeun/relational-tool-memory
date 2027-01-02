"""R8445. Audit hypothetical paths, two actual probes, matched futures and scores."""

from itertools import product

import numpy as np
import rtm_repair_memodayrisk_data as data
from rtm_repair_memodayrisk_check import verify
from rtm_repair_memodayrisk_recount import recount
from rtm_repair_memodaytree_verify import check_live


def worlds(n):
    rng = np.random.default_rng(844001)
    catalog = rng.integers(4, size=(n, 4, 8))
    original = rng.integers(4, size=n)
    exception = rng.integers(4, size=(n, 8)) == 0
    baseline = catalog[np.arange(n), original]
    history = (baseline + exception * rng.integers(1, 4, size=(n, 8))) % 4
    switch = (original + rng.integers(1, 4, size=n)) % 4
    revised = catalog[np.arange(n), switch]
    return (
        catalog,
        history,
        exception,
        np.stack(
            [baseline, history, revised, np.where(exception, history, revised)], axis=1
        ),
    )


def check(d, plan, score):
    n = len(d["item"])
    a, h, special, days = worlds(n)
    np.testing.assert_array_equal(a, d["a"])
    np.testing.assert_array_equal(h, d["h"])
    row = np.arange(n)
    item = d["item"]
    np.testing.assert_array_equal(
        item - 4 + 4 * d["korean"], np.random.default_rng(844002).permutation(row % 8)
    )
    target = days[row, :, item]
    np.testing.assert_array_equal(score["target"], target)
    np.testing.assert_array_equal(score["exception"], special[row, item])
    checks = []
    for m in range(2):
        raw = data.read(8441 + m)
        codes = np.array([c for c in product(range(4), repeat=4) if c[0] != c[2]])
        np.testing.assert_array_equal(raw["codes"], codes)
        pred = np.zeros((n, 4, 4, 4, 4, 3), dtype=np.int64)
        for offset, t in enumerate(codes):
            pred[(slice(None), *t)] = raw["logits"][:, offset].argmax(-1)
        p = {k: x[m] for k, x in plan.items()}
        np.testing.assert_array_equal(p["predictions"], pred)
        np.testing.assert_array_equal(p["off"], raw["off"].argmax(-1))
        verify(a, h, item, pred, p)
        for planner, mode in product(range(4), range(2)):
            code = p["tree"][:, planner, mode]
            first = code // 81
            follow = (code[:, None] // np.array([27, 9, 3, 1])) % 3
            follow += follow >= first[:, None]
            np.testing.assert_array_equal(
                p["questions"][:, planner, mode], np.column_stack((first, follow))
            )
            for fork in range(4):
                r = days[row, fork, first]
                j = follow[row, r]
                s = days[row, fork, j]
                address = (row, first, r, j, s)
                idx = (m, slice(None), fork, planner, mode)
                np.testing.assert_array_equal(
                    score["log"][idx], np.column_stack((first, r, j, s))
                )
                out = np.column_stack(
                    (pred[address], p["best"][address], h[row, item], p["off"])
                )
                np.testing.assert_array_equal(score["choice"][idx], out)
        checks.append(check_live(raw))
    recount(score["choice"], target, score)
    return np.stack(checks)


def report():
    d, plan, score = map(data.read, (8440, 8443, 8444))
    checks = check(d, plan, score)
    return {
        "run": 8445,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8440, 8445)],
        "layout": "32 latent worlds and 324 trees, all real diagnostic reads, recomputed actions, empirical floor across environments and matched bootstrap. Live columns as in R8439. Changed counts compare complete question trees for each planner.",
    }, {
        "checks": checks,
        "changed": (plan["tree"][..., 0] != plan["tree"][..., 1]).sum(1),
        "worst": score["worst"],
        "interval": score["interval"],
        "robust": score["robust"],
        "internal": score["internal"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8445, "verify"), *report())
