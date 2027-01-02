"""Estimate history reliability by randomized verification and downweight only unchecked events."""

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

SEEDS = range(221101001, 221101005)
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
    def device(self, s, k, old=False, regime=None):
        R, F, M, law, ask, test = agent.device(s, k, old, regime)
        if not old:
            return R, F, M, law, ask, test
        assert (s, k) == (self.seed, self.k)

        def wrapped(x, r):
            y = ask(x, r)
            self.data = y.copy()
            self.data.flags.writeable = False
            slot = int(src.net.fresh(s - 100 * k, 41).permutation(8)[k])
            self.level, self.biased = divmod(slot, 2)
            rng = src.net.fresh(s, 38)
            mix = rng.permutation(768)
            if self.biased:
                mix = mix[np.argsort(~x[mix, 0], kind="stable")]
            self.suspect = mix[:256]
            lo, hi = ((0, 0), (1, 85), (86, 170), (171, 256))[self.level]
            self.size = int(src.net.fresh(s, 42).integers(lo, hi + 1))
            bad = y.copy()
            bad[self.suspect[rng.permutation(256)[: self.size]]] *= -1
            return bad

        return R, F, M, law, wrapped, test


def plan(key, R, M, events, seq, log, full=False, audit=None):
    if key in ("all", "uniform"):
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
    if audit is not None:
        h = 0.0
        outside = np.flatnonzero(keep)
        for fit, test in (np.split(outside, 2), np.split(outside, 2)[::-1]):
            take = tuple(col[fit] for col in events)
            par = gate.fit(
                gate.Features(R, M, take), winner(Ledger(R, M, take).C), "four"
            )
            h += (
                np.mean(
                    y[test]
                    * gate.apply(x[test], M[r[test]], par)
                    * u.p.context(R)[1][r[test]]
                )
                * 0.5
            )
        audit.extend(
            [
                round(h * 1e6),
                round(c.mean() * 1e6),
                int(c.mean() < 3 * max(0.0, h) / 16),
                int(c.mean() < 0.0),
            ]
        )
    return np.r_[
        seq[:32], seq[32:][np.argsort(np.round(c[32:], 10), kind="stable")[:32]]
    ]


def trust(y, clean):
    n = int(np.count_nonzero(y[:32]))
    k = int(np.sum(y[:32] != clean[:32]))
    m = n - 2 * k
    return n, k, m if n >= 8 and m * m > n else 0, n + 2


def revised(log, left, num, den, full=False):
    if full:
        w = np.full(len(log.y), den, np.int64)
        w[left] = num
        return log.t.T @ ((log.g * log.y * w)[:, None] * log.x)
    return den * log.C + (num - den) * log.sum(left)


def update(state, book):
    R = state["R"]
    M = state["M"]
    x, r, y = events = state["events"]
    sequence = order(book.seed, book.suspect)
    log = Ledger(R, M, events)
    audit = [book.size, book.level, book.biased]
    choices = {
        key: plan(
            key,
            R,
            M,
            events,
            sequence,
            log,
            audit=audit if key == "influence" else None,
        )
        for key in ("influence", "uniform", "live", "all", "rank")
    }
    np.testing.assert_array_equal(
        choices["influence"], plan("influence", R, M, events, sequence, log, True)
    )
    np.testing.assert_array_equal(choices["live"], choices["influence"])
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
            n, k, num, den = trust(y[idx], target)
            left = np.setdiff1d(sequence, idx)
            assert len(left) == 192
            C = revised(log, left, num, den)
            direct = revised(full, left, num, den, True)
            np.testing.assert_array_equal(C, direct)
            corrected["old"] = winner(C)
            states["checked"] = src.snapshot(full, state)
            states["checked"]["old"] = winner(direct)
            audit.extend([n, k, num, den, int(np.count_nonzero(y[left]))])
            log.flip(diff)
            states["undo"] = src.snapshot(log, state)
            log.flip(idx)
            states["blind"] = src.snapshot(log, state)
            log.flip(idx)
            log.flip(diff)
            states["again"] = src.snapshot(log, state)
            again = revised(log, left, num, den)
            states["again"]["old"] = winner(again)
            np.testing.assert_array_equal(again, C)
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
    state.update(refs=states, reviews=stats, audit=audit)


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
