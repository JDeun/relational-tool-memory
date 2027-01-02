"""One observation for a chosen arm. Regress the realized error in its predicted utility."""

import json

import numpy as np
import rtm_repair_memodaydory_snowfirchat as r
from rtm_repair_memodaydory_snowfirchat import a, b

SEEDS = range(249301001, 249301005)
ARMS = (
    "memory",
    "direct",
    "fixed",
    "greedy",
    "info",
    "long",
    "output",
    "erase",
    "opposite",
)
DIM = 16


def entropy(z):
    return -(z * np.log(np.maximum(z, 1e-300))).sum(-1)


def describe(w, table, flag, first, n):
    # Hypotheses, public second reply, final pair. Only probabilities here.
    mass = table * np.asarray(w, float)[None, :, None, None]
    mass /= mass.sum((1, 2, 3), keepdims=True)
    joint = mass.sum(1)
    reply = joint.sum(-1)
    evidence = mass.sum(-1)
    cause = evidence.sum(-1)
    assert (reply > 0).all() and (cause > 0).all()
    u = joint.max(-1).sum(-1)
    info = entropy(reply) - (cause * entropy(evidence / cause[:, :, None])).sum(-1)
    cond = joint / reply[:, :, None]
    top = cond.max(-1)
    agree = reply[:, first]
    drift = np.abs(cond[:, 0] - cond[:, 1]).sum(-1) / 2
    common = cause[:, 10:].sum(-1)
    z = np.ones(3)
    x = np.column_stack(
        (
            z,
            z * flag,
            z * first,
            z * n / a.N,
            u,
            agree,
            info,
            drift,
            common,
            top[:, 0],
            top[:, 1],
            info * first,
            info * flag,
            common * agree,
            entropy(reply),
            np.abs(top[:, 0] - top[:, 1]),
        )
    )
    assert x.shape == (3, DIM) and np.isfinite(x).all()
    assert (info >= -1e-12).all()
    return x


def maximum(x):
    return int(np.argmax(x >= max(x) - 1e-12))


def pick(x, coef, direct=False):
    residual = np.array([sum(row * coef) for row in x]) if direct else x @ coef
    return maximum(x[:, 4] + residual)


def features(book, table, board, obs):
    return describe(book.w, table, board.flag, obs[1], len(book.events))


def train_stream(seed, block, k, counts, coef, active):
    rng = a.stream(seed, 6 + block, k)
    book = r.Filter(*b.estimate(counts[k % 2]))
    pending = []
    design = []
    departures = 0
    for board, obs, service in r.release(seed, block, k):
        old = a.recover(board.history)
        table = b.project(book.law, board, obs, old)
        x = features(book, table, board, obs)
        chosen = pick(x, coef)
        if rng.random() < 0.15:
            chosen = int(rng.integers(3))
        i = chosen if active else 0
        departures += int(i != 0)
        value = service.ask("sample", i)
        event = r.receipt(board, old, obs, i, value)
        reply = r.predict(board, book.w, table[i, :, event[1][1]])
        pending.append((service, {"sample": reply}, {}, {}))
        design.append(x[i])
        book.observe(event)
    y = np.array([int(all(t["sample"])) for t, *_ in b.grade(pending)])
    return np.stack(design), y, departures


def fit(seed, counts, active):
    x, y = [], []
    coef = np.zeros(DIM)
    changes = 0
    for block in range(4):
        for k in range(8):
            f, v, d = train_stream(seed, block, k, counts, coef, active)
            x.append(f)
            y.append(v)
            changes += d
        features = np.vstack(x)
        realized = np.concatenate(y)
        target = realized - features[:, 4]
        coef = np.linalg.solve(
            features.T @ features + 2 * np.eye(DIM), features.T @ target
        )
    assert features.shape == (768, DIM) and np.isfinite(coef).all()
    return coef, [len(target), changes, int(realized.sum())]


def debug(book, board, obs, table, alt, matrix, coef):
    x = features(book, table, board, obs)
    x0 = describe(book.direct(), alt, board.flag, obs[1], len(book.events))
    i = pick(x, coef)
    assert i == pick(x0, coef, True)
    return i, r.predict(board, book.w, matrix)


def rollout(book, board, obs, service, arm, table, alt, coef):
    direct = arm == "direct"
    w = book.direct() if direct else book.base if arm == "long" else book.w
    mat = alt if direct else table
    x = describe(w, mat, board.flag, obs[1], len(book.events))
    if arm == "output":
        i = 0
    elif arm == "info":
        i = maximum(x[:, 6])
    elif arm in ("greedy", "long"):
        i = maximum(x[:, 4])
    else:
        i = pick(x, coef, direct)
    old = a.recover(board.history)
    event = r.receipt(board, old, obs, i, service.ask(arm, i))
    matrix = mat[i, :, event[1][1]]
    reply = r.predict(board, w, matrix)
    if arm == "erase":
        reply = a.answers(board, 0)
    if arm == "opposite":
        reply = a.answers(board, a.select_code(board, old, True))
    diag = {}
    if arm == "memory":
        check = len(book.events) in (6, 12, 18)

        def read(state):
            return debug(state, board, obs, table, alt, matrix, coef)

        changed = book.audit(len(book.events) // 2, read) if check else 0
        if check:
            assert read(book) == (i, reply)
        diag = {
            "revision": int(check),
            "restored": changed,
            "overrule": int(i != maximum(x[:, 4])),
        }
    book.observe(event)
    return reply, i, diag


def validate(seed, k, counts, trained):
    active, fixed = trained
    books = {n: r.Filter(*b.estimate(counts[k % 2])) for n in ARMS}
    pending = []
    for board, obs, service in r.release(seed, 4, k):
        old = a.recover(board.history)
        main = books["memory"]
        table = b.project(main.law, board, obs, old)
        alt = b.expand(main.law, board, obs, old)
        np.testing.assert_array_equal(table, alt)
        outputs, choices, diag = {}, {}, {}
        for n, book in books.items():
            outputs[n], choices[n], d = rollout(
                book,
                board,
                obs,
                service,
                n,
                table,
                alt,
                fixed if n == "fixed" else active,
            )
            diag.update(d)
        assert (
            outputs["memory"] == outputs["direct"]
            and service.receipts["memory"] == service.receipts["direct"]
        )
        assert main.w == books["direct"].direct()
        pending.append((service, outputs, choices, diag))
    rows = [(s.grade(o), z, o, d) for s, o, z, d in pending]
    return r.summarize(rows, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = a.train(seed)
    active, t = fit(seed, counts, True)
    fixed, u = fit(seed, counts, False)
    return {
        "training": [t, u],
        "rows": [validate(seed, k, counts, (active, fixed)) for k in range(8)],
    }


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
