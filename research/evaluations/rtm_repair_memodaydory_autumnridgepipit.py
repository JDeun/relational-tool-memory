"""Compare fixed-budget selective correction with uniform review of suspected events."""

import json

import numpy as np
import rtm_repair_memodaydory_oakhollowjay as src
from rtm_repair_memodaydory_amberstreamfinch import agent, core, gate, u
from rtm_repair_memodaydory_hollycreekauk import Ledger

SEEDS = range(218101001, 218101005)
CONTROLS = ("dirtyfree", "uniformfree", "livefree", "auditfree")
ALT = (
    "dirty",
    "uniformaligned",
    "liveonly",
    "auditall",
    "blind",
    "checked",
    "undo",
    "again",
)


class Archive(src.Original):
    def open_view(self, key, chosen):
        assert len(chosen) == (256 if key == "all" else 64)
        assert (
            len(np.unique(chosen)) == len(chosen)
            and np.isin(chosen, self.suspect).all()
        )
        assert key not in self.reads
        self.reads[key] = len(chosen)
        return self.data[chosen].copy()


def order(s, ids):
    return src.net.fresh(s, 40).permutation(ids)


def select(key, R, M, events, order0):
    x, r, y = events
    if key == "all":
        return order0
    if key == "uniform":
        return order0[:64]
    if key == "live":
        return order0[np.argsort(y[order0] == 0, kind="stable")[:64]]
    assert key == "rank"
    keep = np.ones(len(y), bool)
    keep[order0] = False
    assert keep.sum() == 512
    sub = tuple(col[keep] for col in events)
    old = gate.history(R, M, sub, u.discover(R, M, sub))
    h = gate.Features(R, M, sub)
    est = gate.fit(h, old, "four")
    j = order0
    pred = gate.apply(x[j], M[r[j]], est) * u.p.context(R)[1][r[j]]
    return j[np.argsort(np.round(y[j] * pred, 10), kind="stable")[:64]]


def update(state, book):
    R = state["R"]
    M = state["M"]
    x, r, y = events = state["events"]
    sequence = order(book.seed, book.suspect)
    plan = {
        key: select(key, R, M, events, sequence)
        for key in ("rank", "uniform", "live", "all")
    }
    book.reads = {}
    log = Ledger(R, M, events)
    base = src.snapshot(log, state)
    states = {"dirty": base}
    stats = []
    for key, idx in plan.items():
        target = book.open_view(key, idx)
        diff = idx[y[idx] != target]
        assert np.array_equal(y[diff], -target[y[idx] != target])
        log.flip(diff)
        corrected = src.snapshot(log, state)
        states[key] = corrected
        ext = y.copy()
        ext[idx] = target
        full = Ledger(R, M, (x, r, ext))
        np.testing.assert_array_equal(log.C, full.C)
        np.testing.assert_array_equal(log.y, ext)
        if key == "rank":
            states["checked"] = src.snapshot(full, state)
            log.flip(diff)
            states["undo"] = src.snapshot(log, state)
            log.flip(idx)
            states["blind"] = src.snapshot(log, state)
            log.flip(idx)
            log.flip(diff)
            states["again"] = src.snapshot(log, state)
            np.testing.assert_array_equal(log.C, full.C)
            np.testing.assert_array_equal(log.y, ext)
        log.flip(diff)
        np.testing.assert_array_equal(log.y, y)
        np.testing.assert_array_equal(log.C, Ledger(R, M, events).C)
        a, b = base["old"], corrected["old"]
        stats.append(
            [
                len(idx),
                int(target.nbytes),
                int(np.count_nonzero(y[idx])),
                len(diff),
                int(a[0] != b[0]),
                int(set(a[1]) != set(b[1])),
            ]
        )
    state.update(states["rank"])
    state.update(refs=states, reviews=stats)


def trial(seed, k, trained, rate, n=256):
    source = Archive(seed, k)

    def augment(state):
        update(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        name = {
            "dirtyfree": "dirty",
            "uniformfree": "uniform",
            "livefree": "live",
            "auditfree": "all",
        }.get(key, "rank")
        return agent.transfer(
            R, F, M, obs, state["refs"][name]["old"], dense, stay=key == "static"
        )

    def extend(state, alt, info):
        table = {}
        for key, sub in state["refs"].items():
            table[key] = agent.transfer(
                state["R1"],
                state["F1"],
                state["M1"],
                state["obs"],
                sub["old"],
                key == "checked",
            )
            alias = {
                "uniform": "uniformaligned",
                "live": "liveonly",
                "all": "auditall",
            }.get(key, key)
            if key != "rank":
                alt[alias] = table[key][0]
        for key, ref in [("checked", "rank"), ("undo", "dirty"), ("again", "rank")]:
            z, (ids, b), p = table[key]
            v, (j, d), w = table[ref]
            np.testing.assert_array_equal(j, ids)
            for i0, i1 in ((v, z), (b, d), (w, p)):
                if key == "checked":
                    np.testing.assert_allclose(i0, i1, atol=2e-12, rtol=0)
                else:
                    np.testing.assert_array_equal(i0, i1)
        stats = []
        for item, key in zip(
            state["reviews"], ("rank", "uniform", "live", "all"), strict=True
        ):
            v, (idx, _), _ = table[key]
            old, (pick, _), _ = table["dirty"]
            stats.extend(
                item + [int(set(idx) != set(pick)), int(np.sum(abs(v - old) > 1e-10))]
            )
        info["reviews"] = stats

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(ALT)
        for key, ref in [
            ("checked", "protected"),
            ("undo", "dirty"),
            ("again", "protected"),
        ]:
            np.testing.assert_array_equal(pred[key], pred[ref])
        held = record["held"] & record["req"] & groups.astype(bool)
        stats = []
        for key in ["protected", "uniformaligned", "liveonly", "auditall"]:
            changed = pred[key] != pred["dirty"]
            stats.extend(
                [int(changed.sum()), int((changed & held).sum()), int(changed.any())]
            )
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
        after=after,
    )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
