"""Select events that could switch a learned relationship before opening any records."""

import json

import numpy as np
from rtm_repair_memodaydory_amberfieldtern import Archive, predict
from rtm_repair_memodaydory_maplefernrail import (
    Ledger,
    agent,
    core,
    src,
    winner,
)
from rtm_repair_memodaydory_maplefernrail import (
    plan as previous,
)

SEEDS = range(223101001, 223101005)
CONTROLS = ("rankfree", "uniformfree", "livefree", "auditfree", "oppositefree")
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
    "opposite",
)


def order(s, ids):
    return src.net.fresh(s, 43).permutation(ids)


def influence(log, seq, full=False):
    g0, j0 = winner(log.C)
    if full:
        matrices = []
        for i in seq:
            y = log.y.copy()
            y[i] *= -1
            matrices.append(log.t.T @ ((log.g * y)[:, None] * log.x))
        allc = np.stack(matrices)
    else:
        delta = (
            log.t[seq, :, None]
            * log.x[seq, None, :]
            * (log.g[seq] * log.y[seq])[:, None, None]
        )
        allc = log.C - 2 * delta
    sq = allc**2
    tags = np.sort(sq[:, 1:, :22], axis=2)[:, :, -2:].sum(2)
    group = tags.argmax(1) + 1
    val = sq[:, 0] + sq[np.arange(len(seq)), group]
    top = np.argsort(-val, axis=1, kind="stable")[:, :2]
    changed = (~np.isin(top, j0)).sum(1)
    # Rank complete switches first, then changed terms, then loss of incumbent score.
    drop = (log.C[0, j0] ** 2 + log.C[g0, j0] ** 2).sum() - (
        sq[:, 0, j0] + sq[:, g0, j0]
    ).sum(1)
    rank = np.lexsort((-drop, -changed, -(group != g0).astype(int), log.y[seq] == 0))
    return rank, group != g0, changed, drop


def plan(key, R, M, events, seq, log, full=False, s=None, audit=None):
    if key in ("rank", "uniform", "all"):
        return previous(key, R, M, events, seq, log, full)
    if key == "opposite":
        return previous("influence", R, M, events, seq, log, full)
    ix, g, h, _d = influence(log, seq[32:], full)
    if audit is not None:
        audit.extend(
            [
                int(g.sum()),
                int((h > 0).sum()),
                int(g[ix[:32]].sum()),
                int((h[ix[:32]] > 0).sum()),
            ]
        )
    return np.r_[seq[:32], seq[32:][ix[:32]]]


def trust(x, y, idx, left, clean):
    valid = y[idx[:32]] != 0
    error = (y[idx[:32]] != clean[:32])[valid]
    pred, _ = predict(x[idx[:32]][valid], error, x[left])
    return (
        len(error),
        int(error.sum()),
        np.rint((1.0 - 2 * pred[0]) * 4096).astype(np.int64),
        4096,
    )


def revised(log, left, num, den, full=False):
    if full:
        weight = np.full(len(log.y), den, np.int64)
        weight[left] = num
        return log.t.T @ ((log.g * log.y * weight)[:, None] * log.x)
    return den * log.C + log.t[left].T @ (
        (log.g[left] * log.y[left] * (num - den))[:, None] * log.x[left]
    )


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
            s=book.seed,
            audit=audit if key == "influence" else None,
        )
        for key in ("influence", "uniform", "live", "all", "rank", "opposite")
    }
    np.testing.assert_array_equal(
        choices["influence"],
        plan("influence", R, M, events, sequence, log, True, s=book.seed),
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
        if key == "opposite":
            left = np.setdiff1d(sequence, idx)
            n, k, num, den = trust(x, y, idx, left, target)
            C = revised(log, left, num, den)
            np.testing.assert_array_equal(C, revised(full, left, num, den, True))
            corrected["old"] = winner(C)
            state["opstats"] = [
                n,
                k,
                int(num.sum()),
                den * len(left),
                int(np.count_nonzero(y[left])),
                len(np.intersect1d(idx, choices["influence"])),
            ]
        if key == "influence":
            left = np.setdiff1d(sequence, idx)
            n, k, num, den = trust(x, y, idx, left, target)
            assert len(left) == 192
            initial_weights = num.copy()
            C = revised(log, left, num, den)
            direct = revised(full, left, num, den, True)
            np.testing.assert_array_equal(C, direct)
            corrected["old"] = winner(C)
            states["checked"] = src.snapshot(full, state)
            states["checked"]["old"] = winner(direct)
            audit.extend(
                [n, k, int(num.sum()), den * len(left), int(np.count_nonzero(y[left]))]
            )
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
    audit.extend(
        [
            book.kind,
            int(np.sum(initial_weights < 0)),
            int(np.intersect1d(choices["influence"], choices["rank"]).size),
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
            "oppositefree": "opposite",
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
            ("influence", "uniform", "live", "all", "rank", "opposite"),
            strict=True,
        ):
            v, (idx, _), _ = table[key]
            old, (pick, _), _ = table["dirty"]
            stats.extend(
                item + [int(set(idx) != set(pick)), int(np.sum(abs(v - old) > 1e-10))]
            )
        info["reviews"] = stats[:40]
        info["opstats"] = stats[40:] + state["opstats"]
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
