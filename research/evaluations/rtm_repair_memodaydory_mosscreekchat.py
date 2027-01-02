"""Reuse an exact candidate ranking when estimating the effect on destinations."""

import json
from time import perf_counter_ns as now

import numpy as np
from rtm_repair_memodaydory_elmhavenjay import Archive as Base
from rtm_repair_memodaydory_elmhavenjay import predict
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

SEEDS = range(231101001, 231101005)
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


class Archive(Base):
    def open_view(self, key, chosen):
        if not key.startswith("step") or key == "step0":
            return super().open_view(key, chosen)
        j = len([t for t in self.reads if t.startswith("step")])
        assert (
            key == f"step{j}" and 1 <= j <= 3 and len(chosen) == (16 if j == 3 else 8)
        )
        assert (
            len(np.unique(chosen)) == len(chosen)
            and np.isin(chosen, self.suspect).all()
        )
        assert not self.seen.intersection(chosen)
        self.seen.update(chosen.tolist())
        self.reads[key] = len(chosen)
        return self.data[chosen].copy()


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


def bounded(log, seq, full=False, diagnostic=None, route=None):
    C = log.C
    group, ids = winner(C)
    mag = abs(C.astype(float))
    tags = np.sqrt(np.sort(mag[1:, :22] ** 2, axis=1)[:, -2:].sum(1))
    top = np.sort(tags)
    terms = np.sort(np.hypot(mag[0], mag[group]))
    gap = min(top[-1] - top[-2], terms[-2] - terms[-3])
    width = (
        2
        * np.abs(log.g[seq] * log.y[seq])
        * np.max(abs(log.t[seq]), axis=1)
        * np.max(abs(log.x[seq]), axis=1)
    )
    safe = (width == 0) | (gap > 2 * np.sqrt(2.0) * width + 1.0e-8)
    if full:
        return influence(log, seq, True)
    old = C[[0, group]][:, ids]
    delta = (
        log.t[seq][:, [0, group], None]
        * log.x[seq][:, None, ids]
        * (log.g[seq] * log.y[seq])[:, None, None]
    )
    drop = (old**2).sum() - ((old - 2 * delta) ** 2).sum((1, 2))
    g = np.zeros(len(seq), bool)
    h = np.zeros(len(seq), int)
    if not safe.all():
        take = seq[~safe]
        allc = (
            C
            - 2
            * log.t[take, :, None]
            * log.x[take, None, :]
            * (log.g[take] * log.y[take])[:, None, None]
        )
        sq = allc**2
        j = np.sort(sq[:, 1:, :22], axis=2)[:, :, -2:].sum(2).argmax(1) + 1
        val = sq[:, 0] + sq[np.arange(len(take)), j]
        cols = np.argsort(-val, axis=1, kind="stable")[:, :2]
        g[~safe] = j != group
        h[~safe] = (~np.isin(cols, ids)).sum(1)
        if route is not None:
            changed = g[~safe] | (h[~safe] > 0)
            for pos, key, top in zip(
                np.flatnonzero(~safe)[changed], j[changed], cols[changed], strict=True
            ):
                route[pos] = (int(key), top)
    rank = np.lexsort((-drop, -h, -g.astype(int), log.y[seq] == 0))
    if diagnostic is not None:
        diagnostic.extend(
            [
                len(seq),
                int(safe.sum()),
                int(((width > 0) & safe).sum()),
                int((g | (h > 0)).sum()),
            ]
        )
    return rank, g, h, drop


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
    follow=None,
    diagnostic=None,
):
    x, _r, y = events
    log = Ledger(R, M, events)
    back = []
    pending = []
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
        route = {}
        ix, g, h, drop = bounded(
            log, available, full, diagnostic if mode == "influence" else None, route
        )
        if check:
            for a, b in zip(
                (ix, g, h, drop), influence(log, available, True), strict=True
            ):
                np.testing.assert_array_equal(a, b)
        if mode in ("influence", "rank", "opposite"):
            used, real = [
                np.concatenate(arr) for arr in zip(*[z[:2] for z in back], strict=True)
            ]
            ok = y[used] != 0
            p = predict(x[used[ok]], real[ok] != y[used[ok]], x[available])[0][0]
            cache = {}

            def signal(j, ids):
                key = (j, *ids)
                if key not in cache:
                    cache[key] = agent.transfer(*current, (j, ids), full)[0]
                return cache[key]

            ref = signal(*winner(log.C))
            scores = np.zeros(len(ix))
            routed = agent.u.p.route(*edges, ref)
            leader = routed.argmax(-1)
            value = np.zeros(len(ix))
            dest = np.zeros(len(ix), int)
            flips = dest.copy()
            keys = [None] * len(ix)
            memo = {}
            for i in np.flatnonzero(g | (h > 0)):
                v = available[i]
                if i in route:
                    group, cols = route[i]
                    if check:
                        mat = log.C - 2 * log.t[v, :, None] * log.x[v, None, :] * (
                            log.g[v] * log.y[v]
                        )
                        g0, c0 = winner(mat)
                        assert g0 == group
                        np.testing.assert_array_equal(c0, cols)
                else:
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
                    alt = signal(group, cols)
                    alternative = agent.u.p.route(*edges, alt)
                    next_id = alternative.argmax(-1)
                    memo[key] = (
                        np.mean(abs(alt - ref)),
                        np.sum(leader != next_id),
                        np.sum((ref >= 0) != (alt >= 0)),
                        (
                            alternative.max(-1)
                            - np.take_along_axis(
                                alternative, leader[..., None], axis=-1
                            )[..., 0]
                        ).sum(),
                    )
                scale, dest[i], flips[i], value[i] = memo[key]
                scores[i] = p[i] * scale
            rank = np.empty_like(ix)
            rank[ix] = np.arange(len(ix))
            base = (rank, -p, -np.round(scores, 9))
            priority = (-p * flips, -p * dest)
            if len(back) == 2 and mode == "influence":
                priority = (*priority, -np.round(p * value, 9))
            ix = np.lexsort((*base, *priority, log.y[available] == 0))
            ix = spread(ix, keys)
            if len(back) == 1:
                ix, details = promote(log, available, ix, g, h, p, full, check)
                m = details[3]
                ix = np.r_[
                    ix[: 2 * m : 2], ix[2 * m : 8 + m], ix[1 : 2 * m : 2], ix[8 + m :]
                ]
                assert len(np.unique(ix)) == len(available)
                pending.extend(available[ix[8 : 8 + m]].tolist())
                if pairs is not None and mode == "influence":
                    pairs.extend(details)
            if trace is not None and len(back) != 2:
                t = ix[:16]
                trace.extend(
                    [
                        len(memo),
                        len({keys[i] for i in t if keys[i] is not None}),
                        int(dest[t].sum()),
                        int(flips[t].sum()),
                    ]
                )
        if len(back) != 2 and (len(back) == 1 or mode == "influence"):
            stats.extend(
                [
                    int(g.sum()),
                    int((h > 0).sum()),
                    int(g[ix[:16]].sum()),
                    int((h[ix[:16]] > 0).sum()),
                ]
            )
        return available[ix[:32]]

    for j in range(4):
        t0 = now()
        if j == 0:
            idx = seq[:32]
        elif j == 1:
            ranked = ranking()
            idx = ranked[:8]
        elif j == 2:
            idx = ranked[8:16] if mode == "rank" else ranking()[:8]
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
    first0, second0 = back[1:3]
    if follow is not None:
        follow.extend(
            [
                len(pending),
                int(np.isin(first0[0][: len(pending)], first0[2]).sum()),
                int(np.isin(pending, second0[0]).sum()),
                int(np.isin(pending, second0[2]).sum()),
                int((~np.isin(second0[0], ranked[8:16])).sum()),
                len(first0[2]),
                len(second0[2]),
            ]
        )
    return (
        idx,
        target,
        stats,
        [len(back[0][2]), len(first0[2]) + len(second0[2]), len(back[3][2])],
        timings,
        log,
    )


def update(state, book, current):
    edges = views(book.seed, book.k, current[0])
    state["variety"] = []
    state["pairs"] = []
    state["follow"] = []
    state["bounds"] = []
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
            follow=state["follow"],
            diagnostic=state["bounds"],
        )
        cached[mode] = clean
        choices[mode] = ix
        phases.extend(counts)
        if mode == "influence":
            audit.extend([info[i] + info[i + 4] for i in range(4)])
            phases.extend(info)
    assert np.array_equal(choices["opposite"][:40], choices["influence"][:40])
    np.testing.assert_array_equal(cached["rank"][:40], cached["influence"][:40])
    np.testing.assert_array_equal(choices["rank"][:40], choices["influence"][:40])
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
        info["follow"] = state["follow"]
        info["bounds"] = state["bounds"]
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
