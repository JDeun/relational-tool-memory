"""Separate the effects of validation, shrinkage and refitting around alignment."""

import json

import numpy as np
from rtm_repair_memodaydory_glassfirauk import (
    agent,
    archive,
    choose,
    evaluate,
    fold,
    net,
)

SEEDS = range(215101001, 215101005)
CONTROLS = ("dirtyfree", "channelfree", "dirtychannelfree", "alignfree")
COMPARE = (
    "aligned",
    "current",
    "channel",
    "dirtychannel",
    "dirty",
    "blind",
    "development",
    "forward",
    "reverseprior",
    "short",
    "lastfull",
    "cvshort",
    "alignedshort",
    "forwardshort",
    "reverseshort",
    "currentbase",
)


def select(z, y):
    return choose(z[:, 1], z[:, 2:4], y)


def mix(z, b):
    return evaluate(z[:, 1:4], b)


def train(s):
    rows = net.development(s)
    X, Z, d, y = rows
    dev = select(d[:, None] * np.column_stack([X[:, 2], Z[:, 1:4]]), y)
    return {"channel": net.optimize(s, rows, "channel"), "dev": dev}


def forecast(R, F, M, obs, state, dense=False):
    hold = np.arange(384).reshape(4, 96)
    predictions = []
    oracle = 0.0
    for idx in hold:
        q, z0 = fold(R, F, M, obs, state, idx, dense)
        predictions.append(q)
        last = select(q, obs[2][idx])
        oracle += last[2]
    p = np.concatenate(predictions)
    best = select(p, obs[2])
    assert best[2] <= oracle + 2e-12
    X, Z, pick, w = net.describe(R, F, M, obs, state, dense)
    z = np.column_stack([X[:, 2], Z[:, 1:4]])
    out = []
    for matrix, choice in [(z, best), (z0, last)]:
        j, a, g, l = choice
        stat = [int(j == i) for i in range(4)] + [
            int(0 < a < 1),
            int(a == 1),
            int(np.rint(1.0e6 * a)),
            int(np.rint(1.0e6 * g)),
            int(np.rint(1.0e6 * (oracle if matrix is z else l))),
        ]
        out.append((mix(matrix, choice), stat))
    before = choose(p[:, 0], p[:, 1:], obs[2])
    grid = np.column_stack(
        [mix(z, last), mix(z0, best), z0[:, 1:4], evaluate(z, before)]
    )
    return out, pick, w, z, p, grid


def trial(seed, k, trained, rate, par, n=256):
    source = archive.Original(seed, k)

    def augment(state):
        archive.repair(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        if key == "alignfree":
            return agent.transfer(R, F, M, obs, state["old"], dense)
        use = state["dirty"] if key.startswith("dirty") else state
        if key.endswith("channelfree"):
            return net.evaluate(par["channel"], net.describe(R, F, M, obs, use, dense))
        data = forecast(R, F, M, obs, use, dense)
        if not dense and key == "active":
            state["result"] = data
        return data[0][0][0], data[1], data[2]

    def extend(state, alt, info):
        current = state["R1"], state["F1"], state["M1"], state["obs"]
        (main, limit), pick, _w, z, _pooled, grid = state["result"]
        alt.update(
            short=limit[0],
            current=z[:, 0],
            aligned=z[:, 1],
            forward=z[:, 2],
            reverseprior=z[:, 3],
            development=mix(z, par["dev"]),
        )
        alt.update(zip(COMPARE[10:], grid.T, strict=True))
        info["trust"] = main[1] + limit[1]
        table = {}
        for key in ("dirty", "blind", "undo", "again", "checked"):
            data = forecast(*current, state[key], key == "checked")
            table[key] = data
            alt[key] = data[0][0][0]
        for key, gold in [
            ("undo", table["dirty"]),
            ("again", state["result"]),
            ("checked", state["result"]),
        ]:
            test = table[key]
            np.testing.assert_array_equal(test[1][0], gold[1][0])
            for v, r in zip(
                [
                    test[1][1],
                    test[2],
                    test[3],
                    test[4],
                    test[5],
                    test[0][0][0],
                    test[0][1][0],
                ],
                [
                    gold[1][1],
                    gold[2],
                    gold[3],
                    gold[4],
                    gold[5],
                    gold[0][0][0],
                    gold[0][1][0],
                ],
                strict=True,
            ):
                if key == "checked":
                    np.testing.assert_allclose(v, r, atol=2.0e-12, rtol=0.0)
                else:
                    np.testing.assert_array_equal(v, r)
        data = net.describe(*current, state)
        before = net.describe(*current, state["dirty"])
        alt.update(
            channel=net.evaluate(par["channel"], data)[0],
            dirtychannel=net.evaluate(par["channel"], before)[0],
        )
        a, b = state["old"], state["dirty"]["old"]
        info["verified"] = [
            source.queries,
            state["delta"],
            int(a[0] != b[0]),
            int(set(a[1]) != set(b[1])),
            int(set(pick[0]) != set(table["dirty"][1][0])),
            int(main[1][:4] != table["dirty"][0][0][1][:4]),
            int(np.sum(abs(alt["channel"] - alt["dirtychannel"]) > 1.0e-10)),
            int(np.sum(abs(state["z"] - alt["dirty"]) > 1.0e-10)),
        ]

    def extra(target, groups, pred, kw, record, state):
        record["compare"].extend(COMPARE)
        for key, other in [
            ("checked", "protected"),
            ("undo", "dirty"),
            ("again", "protected"),
        ]:
            np.testing.assert_array_equal(pred[key], pred[other])
        held = record["held"] & record["req"] & groups.astype(bool)
        stats = []
        for key in ["dirty", "blind", "dirtyfree"]:
            diff = pred[key] != pred["protected"]
            stats.extend([int(diff.sum()), int((diff & held).sum()), int(diff.any())])
        kw["info"]["impact"] = stats

    return agent.compare(
        seed,
        k,
        trained,
        rate,
        n,
        environment=source.device,
        controls=CONTROLS,
        augment=augment,
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
