"""Rank suspect events by disagreement and the change of inferred support."""

import json

import numpy as np
import rtm_repair_memodaydory_autumnridgepipit as prior
from rtm_repair_memodaydory_autumnridgepipit import (
    Ledger,
    agent,
    core,
    gate,
    order,
    src,
    u,
)
from rtm_repair_memodaydory_hollycreekauk import winner

SEEDS = range(219101001, 219101005)
CONTROLS = ("rankfree", "uniformfree", "livefree", "auditfree")
ALT = (
    "dirty",
    "uniformaligned",
    "liveonly",
    "auditall",
    "blind",
    "checked",
    "undo",
    "again",
    "rankonly",
)


class Archive(prior.Archive):
    def record(self, y):
        rng = src.net.fresh(self.seed, 38)
        self.data = y.copy()
        self.data.flags.writeable = False
        self.suspect = rng.permutation(768)[:256]
        self.size = (48, 160)[(self.seed + self.k // 2) % 2]
        bad = y.copy()
        bad[self.suspect[rng.permutation(256)[: self.size]]] *= -1
        return bad


def effects(log, seq):
    C = log.C
    D = (
        (log.g[seq] * log.y[seq])[:, None, None]
        * log.t[seq, :, None]
        * log.x[seq, None, :]
    )
    sq = C**2 - 4 * D * (C - D)
    v = np.partition(sq[:, 1:, :22], -2, axis=2)[:, :, -2:].sum(2)
    tag = 1 + v.argmax(1)
    row = np.arange(len(seq))
    q = sq[:, 0] + sq[row, tag]
    ids = np.argsort(-q, axis=1, kind="stable")[:, :2]
    old, terms = winner(C)
    score = (tag != old).astype(float) + 0.5 * (~np.isin(ids, terms)).sum(1)
    return score, tag, ids


def plan(key, R, M, events, seq, log, full=False, audit=None):
    if key in ("all", "uniform", "live"):
        return prior.select(key, R, M, events, seq)
    x, r, y = events
    keep = np.ones(len(y), bool)
    keep[seq] = False
    sub = tuple(col[keep] for col in events)
    old = winner(Ledger(R, M, sub).C if full else log.C - log.sum(seq))
    est = gate.fit(gate.Features(R, M, sub), old, "four")
    pred = gate.apply(x[seq], M[r[seq]], est) * u.p.context(R)[1][r[seq]]
    c = y[seq] * pred
    if key == "rank":
        return seq[np.argsort(np.round(c, 10), kind="stable")[:64]]
    assert key == "influence"
    e, tag, ids = effects(log, seq)
    q = (1 - c) * (1 + e) * (y[seq] != 0)
    pick = np.argsort(-np.round(q, 10), kind="stable")[:64]
    if audit is not None:
        for i in range(0, 256, 17):
            j = seq[i : i + 1]
            g, t = winner(log.C - 2 * log.sum(j))
            assert g == tag[i]
            np.testing.assert_array_equal(t, ids[i])
        audit.extend(
            [
                int((e > 0).sum()),
                int((e[pick] > 0).sum()),
                int(np.sum(tag != winner(log.C)[0])),
            ]
        )
    return seq[pick]


def update(state, book):
    R = state["R"]
    M = state["M"]
    x, r, y = events = state["events"]
    sequence = order(book.seed, book.suspect)
    log = Ledger(R, M, events)
    audit = [book.size]
    choices = {
        key: plan(key, R, M, events, sequence, log, audit=audit)
        for key in ("influence", "uniform", "live", "all", "rank")
    }
    np.testing.assert_array_equal(
        choices["influence"], plan("influence", R, M, events, sequence, log, True)
    )
    audit.append(len(np.intersect1d(choices["influence"], choices["rank"])))
    state["audit"] = audit
    book.reads = {}
    base = src.snapshot(log, state)
    states = {"dirty": base}
    stats = []
    for key, idx in choices.items():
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
        if key == "influence":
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
    state.update(states["influence"])
    state.update(refs=states, reviews=stats)


def trial(seed, k, trained, rate, n=256):
    source = Archive(seed, k)

    def augment(state):
        update(state, source)

    def interpret(key, state, R, F, M, obs, dense=False):
        name = {
            "rankfree": "rank",
            "uniformfree": "uniform",
            "livefree": "live",
            "auditfree": "all",
        }.get(key, "influence")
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
                "rank": "rankonly",
            }.get(key, key)
            if key != "influence":
                alt[alias] = table[key][0]
        for key, ref in [
            ("checked", "influence"),
            ("undo", "dirty"),
            ("again", "influence"),
        ]:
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
            state["reviews"],
            ("influence", "uniform", "live", "all", "rank"),
            strict=True,
        ):
            v, (idx, _), _ = table[key]
            old, (pick, _), _ = table["dirty"]
            stats.extend(
                item + [int(set(idx) != set(pick)), int(np.sum(abs(v - old) > 1e-10))]
            )
        info["reviews"] = stats
        info["audit"] = state["audit"]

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
        for key in ["protected", "uniformaligned", "liveonly", "auditall", "rankonly"]:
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
