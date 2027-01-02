"""Test archive repair and out-of-sample trust against fitting on all observations."""

import json

import numpy as np
import rtm_repair_memodaydory_oakhollowjay as archive
import rtm_repair_memodaydory_sprucebayfinch as sparse
from rtm_repair_memodaydory_amberstreamfinch import agent, gate, u
from rtm_repair_memodaydory_sprucebayfinch import net

SEEDS = range(213101001, 213101005)
LIMIT = np.sqrt(2 * np.log(60.0))
COMPARE = (
    "aligned",
    "current",
    "channel",
    "sparserow",
    "dirtychannel",
    "dirty",
    "blind",
    "bound",
    "forward",
    "reverseprior",
    "short",
)


def choose(base, choices, y, cost=0.0):
    D = choices - base[:, None]
    V = (D * D).sum(0)
    C = (y - base) @ D
    L = C - cost * np.sqrt(V)
    a = np.divide(L, V, where=V > 1.0e-20, out=np.zeros_like(L)).clip(0, 1)
    merit = 2 * a * L - a * a * V
    j = int(np.argmax(np.round(merit, 12)))
    if merit[j] <= 1.0e-12:
        return 0, 0.0, 0.0, 0.0
    mixed = base + a[j] * D[:, j]
    measured = float(((y - base) ** 2).sum() - ((y - mixed) ** 2).sum())
    np.testing.assert_allclose(
        measured, 2 * a[j] * C[j] - a[j] ** 2 * V[j], atol=1.0e-12, rtol=0.0
    )
    return j + 1, float(a[j]), measured, float(merit[j])


def forecast(R, F, M, obs, state, dense=False):
    old = state["old"]
    obs0 = tuple(r[:288] for r in obs)
    X, r, y = (row[288:] for row in obs)
    H = gate.Features(R, M, obs0, dense)
    F0 = np.vstack([F.reshape(-1, 6), X])
    M0 = np.vstack([M, M[r]])
    b = gate.apply(F0, M0, gate.fit(H, old, "ignore"))
    c, w, _ = agent.posterior(H, old, dense)
    signal, pick = agent.select(F0, M0, c)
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
    out = []
    for cost in (0.0, LIMIT):
        j, a, g, l = choose(pred[:, 0], pred[:, 1:], y, cost)
        final = z[:, 0] + a * (z[:, j] - z[:, 0])
        stat = [int(j == i) for i in range(4)] + [
            int(0 < a < 1),
            int(a == 1),
            *[int(np.rint(1.0e6 * v)) for v in (a, g, l)],
        ]
        out.append((final, stat))
    return out, pick, w, z


def trial(seed, k, trained, rate, par, n=256):
    source = archive.Original(seed, k)

    def augment(state):
        archive.repair(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        if key in ("static", "alignedfree"):
            return agent.transfer(
                R, F, M, obs, state["old"], dense, stay=key == "static"
            )
        use = state["dirty"] if key == "dirtyfree" else state
        data = forecast(R, F, M, obs, use, dense)
        if not dense and key == "active":
            state["result"] = data
        return data[0][0][0], data[1], data[2]

    def extend(state, alt, info):
        current = state["R1"], state["F1"], state["M1"], state["obs"]
        (main, limit), pick, _w, z = state["result"]
        alt.update(
            bound=limit[0],
            current=z[:, 0],
            short=z[:, 1],
            forward=z[:, 2],
            reverseprior=z[:, 3],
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
                [test[1][1], test[2], test[3], test[0][0][0], test[0][1][0]],
                [gold[1][1], gold[2], gold[3], gold[0][0][0], gold[0][1][0]],
                strict=True,
            ):
                if key == "checked":
                    np.testing.assert_allclose(v, r, atol=2.0e-12, rtol=0.0)
                else:
                    np.testing.assert_array_equal(v, r)
        data = net.describe(*current, state)
        before = net.describe(*current, state["dirty"])
        alt.update(
            aligned=data[1][:, 1],
            channel=sparse.apply(par, data, "channel"),
            sparserow=sparse.apply(par, data, "sparse"),
            dirtychannel=sparse.apply(par, before, "channel"),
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
        controls=("dirtyfree", "alignedfree"),
        augment=augment,
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial, sparse.train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
