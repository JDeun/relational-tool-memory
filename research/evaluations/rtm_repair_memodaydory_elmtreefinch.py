"""Audit validation loss, refitting and transfer with the same fitted coefficients."""

import json

import numpy as np
from rtm_repair_memodaydory_crimsonvalelark import (
    COMPARE,
    CONTROLS,
    agent,
    archive,
    forecast,
    mix,
    net,
    select,
    train,
)

SEEDS = range(216101001, 216101005)


def trial(seed, k, trained, rate, par, n=256):
    source = archive.Original(seed, k)
    base = source.device
    assess = []

    def env(s, t, old=False, regime=None):
        out = base(s, t, old, regime)
        if not old:
            assess.append(out[-1])
        return out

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
        (main, limit), pick, _w, z, pooled, grid = state["result"]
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
        pick0 = select(pooled, state["obs"][2])
        np.testing.assert_allclose(mix(z, pick0), state["z"], rtol=0, atol=2e-12)
        np.testing.assert_allclose(
            mix(np.column_stack([z[:, 0], grid[:, 2:5]]), pick0),
            alt["cvshort"],
            rtol=0,
            atol=2e-12,
        )
        state["check"] = [
            alt["alignedshort"],
            alt["aligned"],
            alt["cvshort"],
            state["z"],
        ]
        info["exposure"] = [
            len(state["events"][2]),
            len(state["obs"][2]),
            4 * 288,
            384,
            len(z),
        ]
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
        state["check"].extend([alt["dirty"], alt["blind"]])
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
        report = [assess[-1](value, -1, -1, -1) for value in state["check"]]
        assert all(row[5] == len(state["M1"]) for row in report)
        kw["info"]["signal"] = [row[6] for row in report] + [row[4] for row in report]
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
        environment=env,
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
