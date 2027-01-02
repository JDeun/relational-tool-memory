"""Independent service pairs with matched exogenous changes."""

import json

import rtm_repair_memodaydory_pinegrovewren as c
from rtm_repair_memodaydory_moorlandauk import empty

TICKS = (5, 9, 13, 17, 21)

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_springislewren import (
    Endpoint,
    ReadOnly,
    a,
    clock,
    draw,
    g,
    q,
    query,
    x,
)

SEEDS = range(290101001, 290101017)


def edges(seed, k):
    return int(a.stream(seed, 118, k).integers(3, 14)), int(
        a.stream(seed, 119, k).integers(14, 23)
    )


def release(seed, k, pattern, interrupt, truth, shared):
    block = 4
    turn, latest = edges(shared, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(shared, 120, k).integers(3, 23))
    gap = int(a.stream(shared, 121, k).integers(3, 15))
    rng = a.stream(shared, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else (0.12, 0.72)[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 7 else prob):
            mode ^= 1


def truth_after(seed, k, kind, shared):
    left, right = edges(shared, k)
    links = a.stream(seed, 107, k).permutation(6)
    mask = np.zeros(6, int)
    mask[links[3:]] = 1
    idx = np.flatnonzero((q.d.e.u.LINK == (mask[:, None] == mask)).all((1, 2))).item()
    return [
        int(
            m.GROUP[
                0
                if n < left or kind == "stable"
                else 1
                if n < right or kind == "switch"
                else 2
                if kind == "again"
                else 3,
                idx,
            ]
        )
        for n in range(24)
    ]


class Policy:
    def __init__(self, tag, other=None):
        self.tag, self.other = tag, other
        self.picks = []

    def __call__(self, s, pre, masks, p, bits, signs):
        n = len(signs) + 1
        if n not in TICKS or self.tag == "greedy":
            return x.select(p)
        candidates = (bits[:2].index(bits[2]), 2)
        if self.tag == "exchange":
            j = self.other[len(self.picks)]
            i = candidates[j]
        else:
            i = c.Check(n, "memory" if self.tag == "memory" else "instant", False)(
                s, pre, masks, p, bits, signs
            )
        self.picks.append(int(i == 2))
        return i


def settings(i, k):
    idx = i // 2 + k
    return q.u.KINDS[idx % 4], idx % 8 >= 4


def execute(seed, k, kind, interrupt, shared, coef, tag, policy):
    events = release(seed, k, kind, interrupt, x.truth(seed, k), shared)
    return m.live(events, k % 2, coef, tag, policy)


def report(paths, seed, k, kind, interrupt, shared, coef, controls=None):
    path = paths["memory"]
    for tag, other in paths.items():
        assert c.same_path(path[:4], other[:4])
        if tag != "greedy":
            assert all(path[t - 1].row[6] == other[t - 1].row[6] for t in TICKS)
    pivot = q.v.c.pivot(seed, k)
    if controls is None:
        for v in path:
            v.predictions["reset"] = empty(v.row, v.mask, v.pack)
        damage = m.validate(path, coef, pivot)
    else:
        damage = c.prepare(paths, 5, *controls, coef, pivot)
    rows, tags = c.grade(paths, damage)
    truth = truth_after(seed, k, kind, shared)
    eye = np.eye(10)
    loss = {
        tag: [
            float(np.square(v.probs - eye[g]).sum())
            for v, g in zip(vs, truth, strict=True)
        ]
        for tag, vs in paths.items()
    }

    def part(items):
        return q.a.summary(items, tags)

    out = part(rows)
    out.update(
        kind=kind,
        interrupt=interrupt,
        damage=sum(damage),
        loss=loss,
        checks=[part(rows[n - 1 : n]) for n in TICKS],
        blocks=[part(rows[n - 1 : n + 3]) for n in TICKS],
        choices={
            tag: [int(vs[n - 1].row[2] == 2) for n in TICKS]
            for tag, vs in paths.items()
        },
    )
    return out


def pair(shared, i, k, coef):
    kind, interrupt = settings(i, k)
    assert settings(i + 1, k) == (kind, interrupt)
    rules = [Policy("memory") for _ in range(2)]
    paths = [
        {
            "memory": execute(
                shared + j, k, kind, interrupt, shared, coef, "memory", rule
            )
        }
        for j, rule in enumerate(rules)
    ]
    for j in range(2):
        for tag in ("instant", "greedy", "exchange"):
            policy = Policy(tag, rules[1 - j].picks if tag == "exchange" else None)
            paths[j][tag] = execute(
                shared + j, k, kind, interrupt, shared, coef, tag, policy
            )
        assert len(rules[j].picks) == 5
    result = [
        report(v, shared + j, k, kind, interrupt, shared, coef)
        for j, v in enumerate(paths)
    ]
    for j in range(2):
        assert result[j]["choices"]["exchange"] == rules[1 - j].picks
        assert result[j]["choices"]["memory"] == rules[j].picks
    return result


def batch(shared, i, coef):
    return [
        list(group)
        for group in zip(*(pair(shared, i, k, coef) for k in range(8)), strict=True)
    ]


def study(seeds):
    assert len(seeds) % 2 == 0
    models = m.fit(seeds[0] + 50000)
    reports = [
        g for i in range(0, len(seeds), 2) for g in batch(seeds[i], i, models[1])
    ]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
