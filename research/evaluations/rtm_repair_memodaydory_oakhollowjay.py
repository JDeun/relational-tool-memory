"""Repair only differences verified against the tool's original observation record."""

import json

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as net
from rtm_repair_memodaydory_amberstreamfinch import agent
from rtm_repair_memodaydory_hollycreekauk import Ledger, winner

SEEDS = range(212101001, 212101005)


class Original:
    def __init__(self, seed, k):
        self.seed = seed
        self.k = k
        self.queries = 0

    def record(self, y):
        rng = net.fresh(self.seed, 38)
        self.data = y.copy()
        self.data.flags.writeable = False
        self.suspect = rng.permutation(768)[:256]
        bad = y.copy()
        ids = self.suspect[rng.permutation(256)[:160]]
        bad[ids] *= -1
        return bad

    def read(self, idx):
        assert self.queries == 0 and np.array_equal(idx, self.suspect)
        self.queries += len(idx)
        return self.data[idx].copy()

    def device(self, s, k, old=False, regime=None):
        R, F, M, law, ask, test = agent.device(s, k, old, regime)
        if not old:
            return R, F, M, law, ask, test
        assert (s, k) == (self.seed, self.k)
        self.queries = 0

        def wrapped(x, r):
            return self.record(ask(x, r))

        return R, F, M, law, wrapped, test


def snapshot(log, state):
    x, r, _y = state["events"]
    return {
        "R": state["R"],
        "M": state["M"],
        "events": (x, r, log.y.copy()),
        "old": winner(log.C),
    }


def repair(state, record):
    x, r, y = state["events"]
    log = Ledger(state["R"], state["M"], state["events"])
    dirty = snapshot(log, state)
    idx = record.suspect
    clean = record.read(idx)
    assert record.queries == 256
    different = idx[y[idx] != clean]
    assert np.array_equal(y[different], -clean[y[idx] != clean])
    log.flip(idx)
    blind = snapshot(log, state)
    log.flip(idx)
    log.flip(different)
    fixed = snapshot(log, state)
    assert np.array_equal(log.y[idx], clean)
    checked = y.copy()
    checked[idx] = clean
    other = Ledger(state["R"], state["M"], (x, r, checked))
    np.testing.assert_array_equal(other.C, log.C)
    original = log.C.copy()
    log.flip(different)
    undo = snapshot(log, state)
    np.testing.assert_array_equal(log.y, y)
    np.testing.assert_array_equal(log.C, Ledger(state["R"], state["M"], (x, r, y)).C)
    log.flip(different)
    again = snapshot(log, state)
    np.testing.assert_array_equal(original, log.C)
    state.update(fixed)
    state.update(
        dirty=dirty,
        undo=undo,
        again=again,
        blind=blind,
        checked=snapshot(other, state),
        delta=len(different),
    )


def trial(seed, k, trained, rate, par, n=256):
    source = Original(seed, k)

    def augment(state):
        repair(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        use = state["dirty"] if key == "dirtyfree" else state
        data = net.describe(R, F, M, obs, use, dense)
        if not dense and key == "active":
            state["data"] = data
        return net.evaluate(par["channel"], data, "channel", dense)

    def extend(state, alt, info):
        net.common(state, par, alt, info)
        current = state["R1"], state["F1"], state["M1"], state["obs"]
        table = {}
        for key in ("dirty", "blind", "undo", "again", "checked"):
            dense = key == "checked"
            features = net.describe(*current, state[key], dense)
            table[key] = features
            alt[key] = net.evaluate(par["channel"], features, "channel", dense)[0]
        for key, gold in [
            ("undo", table["dirty"]),
            ("again", state["data"]),
            ("checked", state["data"]),
        ]:
            X, Z, (ids, c), w = table[key]
            x, z, (ii, b), p = gold
            np.testing.assert_array_equal(ids, ii)
            for v, r in zip((X, Z, c, w), (x, z, b, p), strict=True):
                if key == "checked":
                    np.testing.assert_allclose(v, r, rtol=0.0, atol=2.0e-12)
                else:
                    np.testing.assert_array_equal(v, r)
        X, Z, (ids, c), _ = state["data"]
        v, T, (js, b), _ = table["dirty"]
        np.testing.assert_array_equal(v, X)
        _, h, g = net.forward(par["channel"], X, Z)
        _, _, g0 = net.forward(par["channel"], v, T)
        a, b = state["old"], state["dirty"]["old"]
        info["verified"] = [
            source.queries,
            state["delta"],
            int(a[0] != b[0]),
            int(set(a[1]) != set(b[1])),
            int(set(ids) != set(js)),
            int(np.sum(abs(g - g0) > 1.0e-10)),
            int(np.sum(abs(h * (g - g0)) > 1.0e-10)),
            int(np.sum(abs(state["z"] - alt["dirty"]) > 1.0e-10)),
        ]

    def extra(target, groups, pred, kw, record, state):
        record["compare"].extend([*net.COMMON, "dirty", "blind"])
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
        controls=("dirtyfree",),
        augment=augment,
        interpret=interpret,
        extend=extend,
        after=extra,
    )


def study(seeds):
    return [net.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
