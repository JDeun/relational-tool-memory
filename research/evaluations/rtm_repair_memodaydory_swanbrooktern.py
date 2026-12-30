"""Test whether jointly influential upstream corrections alter the most likely downstream destination."""

import json
from time import perf_counter_ns as now

import numpy as np
from rtm_repair_memodaydory_elmhavenjay import Archive
from rtm_repair_memodaydory_silverheathauk import (
    Ledger,
    agent,
    core,
    influence,
    order,
    revised,
    src,
    trust,
    winner,
)

SEEDS = range(227101001, 227101005)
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


def views(s, k, R):
    from rtm_repair_memodaydory_coralbrooklark import incident
    from rtm_repair_memodaydory_olivebrooktern import Compact

    R0, F0, bad, _, _ = incident(s, k)
    return agent.u.p.branches(R, Compact(R0, F0, bad).fit())


def spread(ix, keys):
    seen = set()
    first = []
    rest = []
    for j in ix:
        if keys[j] is None or keys[j] in seen:
            rest.append(j)
        else:
            seen.add(keys[j])
            first.append(j)
    return np.array(first + rest, dtype=int)


def joint(log, seq, full=False):
    a, b = np.triu_indices(len(seq), 1)
    if not len(a):
        return a, b, a.astype(bool), a
    i, j = seq[a], seq[b]
    if full:
        rows = []
        for u0, v0 in zip(i, j, strict=True):
            y = log.y.copy()
            y[[u0, v0]] *= -1
            rows.append(log.t.T @ ((log.g * y)[:, None] * log.x))
        tab = np.stack(rows)
    else:
        terms = (
            log.t[seq, :, None]
            * log.x[seq, None, :]
            * (log.g[seq] * log.y[seq])[:, None, None]
        )
        tab = log.C - 2 * (terms[a] + terms[b])
    g0, j0 = winner(log.C)
    sq = tab**2
    groups = np.sort(sq[:, 1:, :22], axis=2)[:, :, -2:].sum(2).argmax(1) + 1
    cols = np.argsort(
        -(sq[:, 0] + sq[np.arange(len(a)), groups]), kind="stable", axis=1
    )[:, :2]
    return a, b, groups != g0, (~np.isin(cols, j0)).sum(1)


def promote(log, available, ix, g, h, p, full, check):
    keep = (~g) & (h == 0) & (log.y[available] != 0)
    candidates = ix[keep[ix]][:16]
    seq = available[candidates]
    data = joint(log, seq, full)
    if check:
        for l, r in zip(data, joint(log, seq, True), strict=True):
            np.testing.assert_array_equal(l, r)
    a, b, group, changed = data
    i, j = candidates[a], candidates[b]
    valid = group | (changed > 0)
    score = p[i] * p[j]
    order0 = np.lexsort((b, a, -changed, -group.astype(int), -score))
    first = []
    for v in order0:
        if valid[v] and i[v] not in first and j[v] not in first:
            first.extend((i[v], j[v]))
            if len(first) == 8:
                break
    new = np.r_[np.asarray(first, int), ix[~np.isin(ix, first)]]
    assert len(new) == len(ix) and len(set(new)) == len(ix)
    return new, [
        len(a),
        int(valid.sum()),
        int(group.sum()),
        len(first) // 2,
        int((~np.isin(new[:16], ix[:16])).sum()),
    ]


def sequence_review(
    book,
    R,
    M,
    events,
    seq,
    mode,
    current,
    edges,
    full=False,
    check=False,
    trace=None,
    pairs=None,
):
    x, _r, y = events
    log = Ledger(R, M, events)
    back = []
    ranked = None
    timings = [0] * 3
    stats = []

    def ranking():
        available = seq[
            ~np.isin(
                seq,
                np.concatenate([step[0] for step in back])
                if back
                else np.empty(0, int),
            )
        ]
        if not back:
            available = seq[32:]
        ix, g, h, drop = influence(log, available, full)
        if check:
            for a, b in zip(
                (ix, g, h, drop), influence(log, available, True), strict=True
            ):
                np.testing.assert_array_equal(a, b)
        if mode in ("influence", "rank", "opposite"):
            _, _, num, den = trust(x, y, back[0][0], available, back[0][1])
            p = 0.5 * (1 - num / den)
            cache = {}

            def signal(C):
                j, ids = winner(C)
                key = (j, *ids)
                if key not in cache:
                    cache[key] = agent.transfer(*current, (j, ids), full)[0]
                return cache[key]

            ref = signal(log.C)
            scores = np.zeros(len(ix))
            leader = agent.u.p.route(*edges, ref).argmax(-1)
            dest = np.zeros(len(ix), int)
            flips = dest.copy()
            keys = [None] * len(ix)
            memo = {}
            for i in np.flatnonzero(g | (h > 0)):
                v = available[i]
                if full:
                    flip = log.y.copy()
                    flip[v] *= -1
                    C = log.t.T @ ((log.g * flip)[:, None] * log.x)
                else:
                    C = log.C - 2 * log.t[v, :, None] * log.x[v, None, :] * (
                        log.g[v] * log.y[v]
                    )
                group, cols = winner(C)
                keys[i] = key = (group, *sorted(cols))
                if key not in memo:
                    alt = signal(C)
                    next_id = agent.u.p.route(*edges, alt).argmax(-1)
                    memo[key] = (
                        np.mean(abs(alt - ref)),
                        np.sum(leader != next_id),
                        np.sum((ref >= 0) != (alt >= 0)),
                    )
                scale, dest[i], flips[i] = memo[key]
                scores[i] = p[i] * scale
            rank = np.empty_like(ix)
            rank[ix] = np.arange(len(ix))
            base = (rank, -p, -np.round(scores, 9))
            priority = () if mode == "rank" else (-p * flips, -p * dest)
            ix = np.lexsort((*base, *priority, log.y[available] == 0))
            if mode in ("influence", "opposite"):
                ix = spread(ix, keys)
            if mode == "influence":
                ix, details = promote(log, available, ix, g, h, p, full, check)
                if pairs is not None:
                    pairs.extend(details)
            if trace is not None:
                t = ix[:16]
                trace.extend(
                    [
                        len(memo),
                        len({keys[i] for i in t if keys[i] is not None}),
                        int(dest[t].sum()),
                        int(flips[t].sum()),
                    ]
                )
        if back and (len(back) == 1 or mode == "influence"):
            stats.extend(
                [
                    int(g.sum()),
                    int((h > 0).sum()),
                    int(g[ix[:16]].sum()),
                    int((h[ix[:16]] > 0).sum()),
                ]
            )
        return available[ix[:32]]

    for j in range(3):
        t0 = now()
        if j == 0:
            idx = seq[:32]
        elif j == 1:
            ranked = ranking()
            idx = ranked[:16]
        else:
            idx = ranking()[:16]
        t1 = now()
        target = book.open_view(f"step{j}", idx)
        t2 = now()
        diff = idx[y[idx] != target]
        log.flip(diff)
        back.append((idx, target, diff))
        if check:
            np.testing.assert_array_equal(log.C, log.sum(slice(None)))
            assert np.array_equal(log.y[idx], target)
        timings[0] += t1 - t0
        timings[1] += t2 - t1
        timings[2] += now() - t2
    idx, target, _ = [np.concatenate(seq0) for seq0 in zip(*back, strict=True)]
    if check:
        before = log.C.copy()
        for _, _, changed in reversed(back):
            log.flip(changed)
            np.testing.assert_array_equal(log.C, log.sum(slice(None)))
        np.testing.assert_array_equal(log.y, y)
        for _, _, changed in back:
            log.flip(changed)
        np.testing.assert_array_equal(log.C, before)
    assert len(book.seen) == 64 and len(set(idx)) == 64
    return idx, target, stats, [len(v[2]) for v in back], timings, log


def update(state, book, current):
    edges = views(book.seed, book.k, current[0])
    state["variety"] = []
    state["pairs"] = []
    R = state["R"]
    M = state["M"]
    x, r, y = events = state["events"]
    sequence = order(book.seed, book.suspect)
    log = Ledger(R, M, events)
    audit = [book.size, book.level, book.biased]
    cached = {}
    choices = {}
    phases = []
    for mode in ("influence", "rank", "opposite"):
        book.reads = {}
        ix, clean, info, counts, _, _ = sequence_review(
            book,
            R,
            M,
            events,
            sequence,
            mode,
            current,
            edges,
            check=True,
            trace=state["variety"],
            pairs=state["pairs"],
        )
        cached[mode] = clean
        choices[mode] = ix
        phases.extend(counts)
        if mode == "influence":
            audit.extend([info[i] + info[i + 4] for i in range(4)])
            phases.extend(info)
    assert np.array_equal(choices["opposite"][:32], choices["influence"][:32])
    np.testing.assert_array_equal(cached["rank"][:32], cached["influence"][:32])
    cached["live"] = cached["influence"]
    choices = {
        "influence": choices["influence"],
        "uniform": sequence[:64],
        "live": choices["influence"],
        "all": sequence,
        "rank": choices["rank"],
        "opposite": choices["opposite"],
    }
    book.reads = {}
    state["phases"] = phases
    base = src.snapshot(log, state)
    states = {"dirty": base}
    stats = []
    for key, idx in choices.items():
        target = cached[key] if key in cached else book.open_view(key, idx)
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
        if key in ("opposite", "rank"):
            left = np.setdiff1d(sequence, idx)
            n, k, num, den = trust(x, y, idx, left, target)
            C = revised(log, left, num, den)
            np.testing.assert_array_equal(C, revised(full, left, num, den, True))
            corrected["old"] = winner(C)
            if key == "opposite":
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

    def interpret(key, state, R, F, M, obs, dense=False):
        inputs = (
            *state["events"],
            state["R"],
            state["M"],
            source.suspect,
            R,
            F,
            M,
            *obs,
        )
        if "refs" not in state:
            update(state, source, (R, F, M, obs))
            state["verified_inputs"] = tuple(x.copy() for x in inputs)
        else:
            for lhs, rhs in zip(inputs, state["verified_inputs"], strict=True):
                np.testing.assert_array_equal(lhs, rhs)
            state["old"] = state["refs"]["influence"]["old"]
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
        info["pairs"] = state["pairs"]
        info["audit"] = state["audit"]
        info["variety"] = state["variety"]
        info["phases"] = state["phases"]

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
        interpret=interpret,
        extend=extend,
        after=after,
    )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
