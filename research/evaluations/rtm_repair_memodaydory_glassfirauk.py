"""Pool disjoint validation predictions, then refit the selected mixture."""

import json

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as net
import rtm_repair_memodaydory_oakhollowjay as archive
from rtm_repair_memodaydory_amberstreamfinch import agent, gate, u
from rtm_repair_memodaydory_riverelmtern import choose

SEEDS = range(214101001, 214101005)
CONTROLS = ("dirtyfree", "channelfree", "dirtychannelfree")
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
)


def train(s):
    rows = net.development(s)
    X, Z, d, y = rows
    dev = choose(d * X[:, 2], d[:, None] * Z[:, 1:4], y)
    return {"channel": net.optimize(s, rows, "channel"), "dev": dev}


def fold(R, F, M, obs, state, idx, dense):
    old = state["old"]
    hold = np.zeros(384, bool)
    hold[idx] = True
    assert hold.sum() == 96
    obs0 = tuple(a[~hold] for a in obs)
    X, r, _y = (a[hold] for a in obs)
    H = gate.Features(R, M, obs0, dense)
    F0 = np.vstack([F.reshape(-1, 6), X])
    M0 = np.vstack([M, M[r]])
    b = gate.apply(F0, M0, gate.fit(H, old, "ignore"))
    c, _w, _ = agent.posterior(H, old, dense)
    signal, _pick = agent.select(F0, M0, c)
    slope = net.center(state, old, state["events"], dense)
    ids, p = agent.hypotheses(old)
    vals = [b, signal]
    for beta in (slope, -slope):
        result = agent.solve(H, ids, dense, beta)
        coef, _, _ = agent.combine(H, ids, p, *result)
        vals.append(agent.select(F0, M0, coef)[0])
    candidates = np.column_stack(vals)
    z = candidates[: len(M)]
    pred = candidates[len(M) :] * u.p.context(R)[1][r, None]
    return pred, z


def evaluate(z, choice):
    j, a = choice[:2]
    return z[:, 0] + a * (z[:, j] - z[:, 0])


def forecast(R, F, M, obs, state, dense=False):
    hold = np.arange(384).reshape(4, 96)
    predictions = []
    oracle = 0.0
    for idx in hold:
        q, z0 = fold(R, F, M, obs, state, idx, dense)
        predictions.append(q)
        last = choose(q[:, 0], q[:, 1:], obs[2][idx])
        oracle += last[2]
    p = np.concatenate(predictions)
    best = choose(p[:, 0], p[:, 1:], obs[2])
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
        out.append((evaluate(matrix, choice), stat))
    return out, pick, w, z, p


def trial(seed, k, trained, rate, par, n=256):
    source = archive.Original(seed, k)

    def augment(state):
        archive.repair(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        use = state["dirty"] if key.startswith("dirty") else state
        if key.endswith("channelfree"):
            return net.evaluate(par["channel"], net.describe(R, F, M, obs, use, dense))
        data = forecast(R, F, M, obs, use, dense)
        if not dense and key == "active":
            state["result"] = data
        return data[0][0][0], data[1], data[2]

    def extend(state, alt, info):
        current = state["R1"], state["F1"], state["M1"], state["obs"]
        (main, limit), pick, _w, z, _pooled = state["result"]
        alt.update(
            short=limit[0],
            current=z[:, 0],
            aligned=z[:, 1],
            forward=z[:, 2],
            reverseprior=z[:, 3],
            development=evaluate(z, par["dev"]),
        )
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
                [test[1][1], test[2], test[3], test[4], test[0][0][0], test[0][1][0]],
                [gold[1][1], gold[2], gold[3], gold[4], gold[0][0][0], gold[0][1][0]],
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
