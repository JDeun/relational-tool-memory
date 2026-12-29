"""Compile both possible probes into a table of relation features."""

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_copperfirthswift as y
import rtm_repair_memodaydory_greenbriartern as joint
import rtm_repair_memodaydory_reedshoalrail as x
from rtm_repair_memodaydory_quartzriverjay import (
    aggregate,
    fit_cost,
    prior,
    replace,
    same,
    transfer,
)
from rtm_repair_memodaydory_reedshoalrail import b, c, e, m, u

SEEDS = range(154601001, 154601005)
CPU = range(154641001, 154641004)
ARMS = ("memory", "direct", "thin", "matrix", "blocks", "four", "replay", "variance")


def scenario(seed, n, k):
    rng = np.random.default_rng(seed)
    tags = rng.random((9, n)) < 0.5
    if k in (4, 8):
        laws = m.schedule(rng, n, 8)
        if k == 4:
            kind = rng.random(n)
            order = ((kind >= 0.4) & tags) ^ (rng.random((9, n)) < 0.125)
            init = laws[0].copy()
            paired = np.where(order[..., None], init[:, ::-1], init)
            laws = np.where((kind >= 0.8)[None, :, None], laws, paired)
    else:
        p, q = {1: (0.08, 0.88), 2: (0.08, 0.88), 3: (0.05, 0.05), 9: (0.12, 0.8)}.get(
            k, (0.05, 0.95)
        )
        init = np.where((rng.random(n) < 0.5)[:, None], [p, q], [q, p])
        switch = tags.copy() if k in (1, 5, 7, 9) else np.zeros_like(tags)
        if k in (5, 6):
            switch[-1] ^= True
        if k in (7, 9):
            switch ^= rng.random(tags.shape) < (0.2 if k == 7 else 0.15)
        laws = np.where(switch[..., None], init[:, ::-1], init)

    def stream():
        for delta in laws:
            spec = (
                b.Params(0.06, 0.82, delta, 0.18) if k == 9 else b.Params(delta=delta)
            )
            yield b.Tool(rng, (n, 2), spec, 6)

    # Evaluators may consult the true last law only after locking all decisions.
    return tags, stream(), laws[-1]


def compile_features(model, arm):
    if arm not in ("memory", "direct", "thin", "replay"):
        return None
    rows = model.base.plan.latest
    part = rows[[3, 4, 2]]
    part[2] *= 1 - model.base.params.error
    return joint.features(rows[:3], part)


def projected(plan, table, p, idx, obs, prob, coin, thin):
    state = np.einsum("...i,...ijk->...jk", plan.read[idx], table[obs])
    weight = prob.reshape(-1, 3, 3) / np.outer(x.ALPHA, x.ALPHA)
    left = state[:, 0] @ weight
    right = state[:, 1].swapaxes(-1, -2)
    if thin:
        first = left[:, :2] @ right
        base, one, two = first[:, :, :2], left[:, 2:] @ right[:, :, :2], first[:, :, 2:]
    else:
        mat = left @ right
        base, one, two = mat[:, :2, :2], mat[:, 2:, :2], mat[:, :2, 2:]
    f = joint.extra(base)
    scores = np.column_stack(
        [joint.extra(a) + joint.extra(base - a) - f for a in (one, two)]
    ) / (192**2 * base[:, 0, 0, None])
    scores[obs == 2] = 0.0
    near = abs(abs(scores[:, 0] - scores[:, 1]) - 1e-14) <= 2e-15
    pick = b.choose(scores, coin)
    if near.any():
        pick[near] = x.select(
            b.ending(plan, idx[near], obs[near], p), prob[near], coin[near]
        )
    return pick


def decide(t, model, idx, archive, tags, bank, arm, table):
    p, _, plan, _, _ = model.base
    prob = prior(model, archive, tags, bank, arm)
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    if arm == "variance":
        which = c.choose(plan.gain[5], idx, obs, coin, "best")
    elif table is not None:
        which = projected(plan, table, p, idx, obs, prob, coin, arm == "thin")
    elif arm in ("matrix", "blocks"):
        which = joint.select(
            b.ending(plan, idx, obs, p), prob, obs, coin, arm == "blocks"
        )[0]
    else:
        which = x.select(b.ending(plan, idx, obs, p), prob, coin)
    row = c.step(t, 5, which)
    address = idx * 7 + row.digit
    ans = b.joint(m.normalize(e.moments(plan, address), prob), b.observe_target(t))
    return prob, which, row.reply, address, ans


def exercise(pair, model, arm, table, check=False):
    tags, stream = pair
    _, _, plan, R, _ = model.base
    n = tags.shape[1]
    start = now()
    buf, archive = m.history(stream, plan)
    mark = now()
    t = next(stream)
    prefix, idx = b.prefix(t, plan)
    prefix_buf = u.pack(prefix)
    step = now()
    fast = arm != "replay"
    bank = aggregate(plan, archive, tags, R.ravel(), model.eps) if fast else None
    written = now()
    buf, archive, tags, bank = transfer(buf, archive, tags, bank, arm)
    received = now()
    pred = decide(t, model, idx, archive, tags, bank, arm, table)
    mark2 = now()
    stamps = [start, mark, step, written, received, mark2]
    states = [pred]
    if check:
        logs = [(buf.copy(), archive.copy(), tags.copy())]
    for _ in range(3):
        edit, new = u.flip(buf[-1], archive[-1])
        if fast:
            bank = replace(bank, plan, R.ravel(), tags[-2], archive[-1], new, model.eps)
        buf = buf.copy()
        archive = archive.copy()
        buf[-1] = edit
        archive[-1] = new
        buf, archive, tags, bank = transfer(buf, archive, tags, bank, arm)
        states.append(decide(t, model, idx, archive, tags, bank, arm, table))
        stamps.append(now())
        if check:
            logs.append((buf.copy(), archive.copy(), tags.copy()))
    for j in range(2):
        for v, w in zip(states[j][1:], states[j + 2][1:]):
            assert np.array_equal(v, w)
        assert np.max(abs(states[j][0] - states[j + 2][0])) < 2e-12
    assert t.calls == 9 * n and buf.nbytes == 48 * n and prefix_buf.nbytes == 5 * n
    assert archive.nbytes == 64 * n and tags.nbytes == 9 * n
    if fast:
        assert bank.nbytes == 128 * n
    if check:
        for j, (raw, addr, mode) in enumerate(logs):
            np.testing.assert_array_equal(
                np.stack([c.address(u.unpack(y)) for y in raw]), addr
            )
            if j >= 2:
                for left, right in zip(logs[j], logs[j - 2]):
                    np.testing.assert_array_equal(left, right)
        fixed = b.joint(
            m.normalize(e.moments(plan, pred[3]), states[1][0]), b.observe_target(t)
        )
        return logs, states, fixed, t.truth[-1]
    return (
        [y - z for y, z in zip(stamps[1:], stamps)],
        b.hits(states[0][-1] == t.truth[-1]),
        int((states[0][-1] != states[1][-1]).sum()),
        int((states[0][1] != states[1][1]).sum()),
    )


def inputs(seed, n, k):
    tags, stream, _ = scenario(seed, n, k)
    return tags, iter(list(stream))


def trial(seed, k, model, n=512):
    err = 0.0
    for arm in ARMS[:7]:
        logs, states, fixed, truth = exercise(
            inputs(seed, n, k), model, arm, compile_features(model, arm), True
        )
        if arm == "memory":
            rr, base, ref = logs, states, fixed
        else:
            for left, right in zip(logs, rr):
                for v, w in zip(left, right):
                    np.testing.assert_array_equal(v, w)
            for left, right in zip(states, base):
                same(left, right)
                err = max(err, float(np.max(abs(left[0] - right[0]))))
            np.testing.assert_array_equal(fixed, ref)
    before, after = base[:2]
    return [
        b.hits(before[-1] == truth),
        int((before[1] != after[1]).sum()),
        int((before[-1] != after[-1]).sum()),
        int((ref != after[-1]).sum()),
        err,
    ]


def study(seeds):
    out = []
    for s in seeds:
        model, _, _ = y.fit(s, False)
        out.append([trial(s + j * 100, k, model) for j, k in enumerate(m.CASES)])
    return out


def worker(seed, n, arm):
    before = u.peak()
    start = now()
    p, r, h, w = json.load(sys.stdin)
    p = b.Params(*p)
    pairs = [inputs(seed + 100 * k, n, k) for k in range(1, 9)]
    loaded = now()
    model = y.Model(
        m.Model(p, None, e.build(p), np.asarray(r), 1.0),
        h,
        np.asarray(w),
        np.asarray(w),
    )
    table = compile_features(model, arm)
    prepared = now()
    warm = u.peak()
    rows = [exercise(pair, model, arm, table) for pair in pairs]
    end = now()
    return {
        "seed": seed,
        "n": n,
        "arm": arm,
        "before": before,
        "warm": warm,
        "peak": u.peak(),
        "prepare": loaded - start,
        "compile": prepared - loaded,
        "serve": end - prepared,
        "total": end - start,
        "rows": rows,
    }


def child(*args, data=None):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, *map(str, args)], input=json.dumps(data).encode()
        )
    )


def schedule():
    for j, s in enumerate(CPU):
        for n in (128, 2048):
            for i in range(len(ARMS)):
                yield s, n, ARMS[(i + j * 3 + int(n == 2048) * 2) % len(ARMS)]


def measure():
    output = []
    models = {}
    for s, n, arm in schedule():
        key = s, "common"
        if key not in models:
            models[key] = child("train", s, key[1])
        train_record = models[key]
        item = child("worker", s, n, arm, data=train_record["parameters"])
        item.update(
            training={k: v for k, v in train_record.items() if k != "parameters"}
        )
        output.append(item)
    verify(output)
    return output


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        assert r["peak"] >= r["warm"] >= r["before"] > 0 and len(r["rows"]) == 8
        assert r["total"] == r["prepare"] + r["compile"] + r["serve"]
        assert r["serve"] >= sum(sum(z[0]) for z in r["rows"])
        assert (
            r["training"]["fit"] > 0
            and r["training"]["peak"] >= r["training"]["before"]
        )
        for parts, (hit_x, hit_y, both), count, k in r["rows"]:
            assert (
                len(parts) == 8
                and min(parts) >= 0
                and 0 <= both <= min(hit_x, hit_y) <= r["n"]
            )
            assert max(hit_x, hit_y) <= r["n"] and hit_x + hit_y - both <= r["n"]
            assert 0 <= count <= 2 * r["n"] and 0 <= k <= r["n"]
        if r["arm"] in ARMS[1:7]:
            q = next(
                t
                for t in rows
                if t["seed"] == r["seed"] and t["n"] == r["n"] and t["arm"] == "memory"
            )
            assert [z[1:] for z in q["rows"]] == [z[1:] for z in r["rows"]]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = fit_cost(int(args[1]), args[2])
    elif args[0] == "worker":
        out = worker(int(args[1]), int(args[2]), args[3])
    elif args == ["measure"]:
        out = measure()
    elif args[0] == "verify":
        verify(json.loads(Path(args[1]).read_text()))
        out = "verified"
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
