"""Accept or veto prior coefficients using independent paired development tasks."""

import json

import numpy as np
from rtm_repair_memodaydory_cedarheathwren import core, features
from rtm_repair_memodaydory_elmtreefinch import agent, archive, net

SEEDS = range(217101001, 217101005)
CONTROLS = ("dirtyfree", "blendfree", "alignfree")
COMPARE = (
    "aligned",
    "current",
    "blend",
    "dirtyblend",
    "dirty",
    "blind",
    "development",
    "forward",
    "reverseprior",
    "swappedmix",
)


def combine(data):
    X, Z = data[:2]
    return features(X, Z).mean(0), 0.5 * (Z[:, 1] + Z[:, 2])


def train(s):
    design = []
    outcomes = []

    def dev(z, k, t, r):
        def interpret(key, state, R, F, M, obs, dense=False):
            if key == "active" and dense:
                state["data"] = net.describe(R, F, M, obs, state, True)
            return agent.transfer(
                R, F, M, obs, state["old"], dense, stay=key == "static"
            )

        def extend(state, alt, info):
            f, alt["blend"] = combine(state["data"])
            design.append(f)

        def after(target, groups, pred, kw, record, state):
            def reward(key):
                return (pred[key] == target).reshape(-1, 2).all(1).mean()

            outcomes.append(reward("blend") - reward("protected"))

        return agent.compare(
            z, k, t, r, 96, controls=(), interpret=interpret, extend=extend, after=after
        )

    core.batch(s + 4, dev)
    x, y = np.stack(design), np.array(outcomes)
    return np.linalg.solve(x.T @ x + 0.5 * np.eye(8), x.T @ y), y.sum()


def forecast(R, F, M, obs, state, par, dense=False):
    data = net.describe(R, F, M, obs, state, dense)
    f, b = combine(data)
    a = data[1][:, 1]
    gain = round(float(f @ par[0]), 12)
    return (b if gain > 0 else a), *data[2:], data, gain, b


def trial(seed, k, trained, rate, par, n=256):
    source = archive.Original(seed, k)

    def augment(state):
        archive.repair(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        if key in ("static", "alignfree"):
            return agent.transfer(
                R, F, M, obs, state["old"], dense, stay=key == "static"
            )
        use = state["dirty"] if key == "dirtyfree" else state
        out = forecast(R, F, M, obs, use, par, dense)
        if not dense and key == "active":
            state["result"] = out
        if key == "blendfree":
            return out[5], out[1], out[2]
        return out[:3]

    def extend(state, alt, info):
        current = (state["R1"], state["F1"], state["M1"], state["obs"])
        main, pick, _, data, gain, b = state["result"]
        X, Z = data[:2]
        alt.update(
            aligned=Z[:, 1],
            current=X[:, 2],
            blend=b,
            forward=Z[:, 2],
            reverseprior=Z[:, 3],
            swappedmix=0.5 * (Z[:, 1] + Z[:, 3]),
            development=b if par[1] > 1.0e-12 else Z[:, 1],
        )
        table = {}
        for key in ("dirty", "blind", "undo", "again", "checked"):
            q = forecast(*current, state[key], par, key == "checked")
            table[key] = q
            alt[key] = q[0]
        for key, gold in [
            ("undo", table["dirty"]),
            ("again", state["result"]),
            ("checked", state["result"]),
        ]:
            test = table[key]
            np.testing.assert_array_equal(test[1][0], gold[1][0])

            def unpack(x):
                return (x[0], x[1][1], x[2], *x[3][:2], x[4], x[5])

            for h, j in zip(unpack(test), unpack(gold), strict=True):
                if key == "checked":
                    np.testing.assert_allclose(h, j, atol=2e-12, rtol=0.0)
                else:
                    np.testing.assert_array_equal(h, j)
        a0, b0 = state["old"], state["dirty"]["old"]
        old = table["dirty"]
        alt["dirtyblend"] = old[5]
        info["verified"] = [
            source.queries,
            state["delta"],
            int(a0[0] != b0[0]),
            int(set(a0[1]) != set(b0[1])),
            int(set(pick[0]) != set(old[1][0])),
            int((gain > 0) != (old[4] > 0)),
            int(np.sum(abs(b - old[5]) > 1.0e-10)),
            int(np.sum(abs(main - old[0]) > 1.0e-10)),
        ]
        info["veto"] = [
            int(gain > 0),
            int(old[4] > 0),
            round(96 * par[1]),
            round(gain * 1.0e6),
            int(np.sum(abs(b - Z[:, 1]) > 1e-10)),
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
