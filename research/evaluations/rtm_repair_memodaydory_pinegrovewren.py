"""Unconstrained actions following a single information-seeking request."""

import json

import rtm_repair_memodaydory_ridgeheathowl as info
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_moorlandauk import release
from rtm_repair_memodaydory_springislewren import a, b, f, lut, own, q, x

SEEDS = range(288501001, 288501009)


class Check(info.Policy):
    def __init__(self, tick, tag, lock):
        super().__init__(tick, tag)
        self.lock = lock

    def __call__(self, s, pre, masks, p, bits, signs):
        if len(signs) + 1 == self.tick or self.lock:
            return super().__call__(s, pre, masks, p, bits, signs)
        return x.select(p)


def tick_for(seed, k):
    return int(a.stream(seed, 123, k).integers(6, 20))


def same_path(left, right):
    return all(
        u.row[2] == v.row[2] and u.after == v.after
        for u, v in zip(left, right, strict=True)
    )


def prepare(paths, tick, weights, model, bank, coef, pivot):
    path = paths["memory"]
    for vs in paths.values():
        assert same_path(path[: tick - 1], vs[: tick - 1])
    for v in path:
        m.controls(v, m.evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
    return m.validate(path, coef, pivot)


def grade(paths, damage):
    logs = [[(v.row, v.predictions) for v in path] for path in paths.values()]
    own.grade(logs)
    routes = {tag: (i, tag) for i, path in enumerate(logs) for tag in path[0][1]}
    assert len(routes) == sum(len(path[0][1]) for path in logs)
    records = [
        q.v.c.record(frames, routes, damage[n], n)
        for n, frames in enumerate(zip(*logs, strict=True))
    ]
    return records, tuple(routes)


def summarize(paths, damage, kind, interrupt, tick):
    rows, tags = grade(paths, damage)
    base = q.a.summary(rows, tags)
    n = tick - 1
    base.update(
        kind=kind,
        interrupt=interrupt,
        tick=tick,
        damage=sum(damage),
        window=[q.a.summary([r], tags) for r in rows[n : n + 4]],
    )
    return base


def run(seed, k, kind, interrupt, weights, model, bank, models):
    tick = tick_for(seed, k)
    choices = {
        "memory": Check(tick, "memory", False),
        "instant": Check(tick, "instant", False),
        "scheduled": Check(tick, "memory", True),
        "locked": Check(tick, "instant", True),
        "greedy": None,
    }

    def stream():
        return release(seed, k, kind, interrupt, x.truth(seed, k))

    paths = {
        tag: m.live(stream(), k % 2, models[1], tag, choose)
        for tag, choose in choices.items()
    }
    check = choices["memory"].info
    n = tick - 1
    for tag, choose in choices.items():
        if tag == "greedy":
            continue
        assert choose.info == check
        path = paths[tag]
        assert (
            path[n].row[6] == check["sign"]
            and path[n].row[2] == check["high" if choose.tag == "memory" else "best"]
        )
        if choose.lock:
            assert [v.row[2] for v in path[n + 1 : n + 4]] == [0, 2, 0]
    assert same_path(paths["scheduled"][:tick], paths["memory"][:tick])
    assert same_path(paths["locked"][:tick], paths["instant"][:tick])
    if check["high"] == check["best"]:
        assert same_path(paths["memory"], paths["instant"]) and same_path(
            paths["scheduled"], paths["locked"]
        )
    damage = prepare(paths, tick, weights, model, bank, models[1], q.v.c.pivot(seed, k))
    result = summarize(paths, damage, kind, interrupt, tick)
    result.update(policy=check)
    return result


def batch(seed, idx, weights, model, bank, models):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = m.fit(seeds[0] + 50000)
    reports = [batch(s, i, weights, model, bank, models) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [t.tolist() for t in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
