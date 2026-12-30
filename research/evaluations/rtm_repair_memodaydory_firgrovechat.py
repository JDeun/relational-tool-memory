"""Learn when to continue, reopen or isolate before a local clock operation."""

import json
from math import prod

import numpy as np
import rtm_repair_memodaydory_orchardcoastjay as b
from rtm_repair_memodaydory_orchardcoastjay import a

SEEDS = range(248501001, 248501005)
ARMS = (
    "memory",
    "direct",
    "long",
    "recent",
    "solo",
    "residual",
    "output",
    "erase",
    "opposite",
)


def split(seed, block, k):
    return int(a.stream(seed, 2, block).integers(8, 17, size=8)[k])


def series(seed, block, k):
    cut = split(seed, block, k)
    base = 20 + 16 * block
    yield from b.release(seed, k % 4, base + k - (k % 4), cut)
    yield from b.release(seed, k, base + 8, a.N - cut)


def probability(values):
    total = sum(values)
    assert total > 0
    return np.array([x / total for x in values])


def weights(book, external):
    if external:
        seq = [r[0] for r in book.records]
        full = b.posterior(book.prior, seq, book.law)
        last = b.posterior([1] * 20, seq[-5:], book.law)
    else:
        full = book.w
        last = [prod(row[j] for _, row in book.records[-5:]) for j in range(20)]
    return full, last, book.prior[:10] + [0] * 10


def features(book, belief, flag):
    long, short = (probability(x) for x in belief[:2])
    n = len(book.records)
    values = [1.0, flag, n / a.N]
    for w in (long, short):
        share = w[10:]
        values.extend((share.sum(), share.max(), share @ share))
    values.extend((long[10:] @ short[10:], abs(long - short).sum()))
    for length in (n, 5):
        seq = book.records[-length:]
        values.append(sum(x != y for ((_, x), (_, y)), _ in seq) / max(1, len(seq)))
    return np.array(values)


def outcomes(book, obs, cell, bit):
    event = (obs, (cell, bit))
    likelihood = b.evidence(book.law, event)
    book.write(event, likelihood)


def collect(seed, block, k, counts):
    book = b.Ledger(*b.estimate(counts[k % 2]))
    features_seen = []
    calls = []
    for board, obs, service in series(seed, block, k):
        old = a.recover(board.history)
        paths = weights(book, False)
        features_seen.append(features(book, paths, board.flag))
        table = b.project(book.law, board, obs, old)[0]
        answer = service.ask("fixed", 0)
        cell = board.options[0]
        y = int(a.actual(board, old, cell, answer))
        proposals = {
            i: a.answers(board, int(b.contract(w, table[:, y]).argmax()))
            for i, w in enumerate(paths)
        }
        calls.append((service, proposals, {}, {}))
        outcomes(book, obs, cell.cell, y)
    labels = [[int(all(t[j])) for j in range(3)] for t, *_ in b.grade(calls)]
    return np.array(features_seen), np.array(labels, float)


def fit(seed, counts):
    runs = [collect(seed, block, k, counts) for block in range(4) for k in range(8)]
    x, y = [np.vstack(v) for v in zip(*runs, strict=True)]
    assert x.shape == (768, 13)
    rng = a.stream(seed, 3, 0)
    W = rng.normal(0, 0.22, (13, 12))
    V = rng.normal(0, 0.22, (12, 3))
    for _ in range(180):
        h = np.maximum(0, x @ W)
        residual = (h @ V - y) / len(x)
        dw = x.T @ ((residual @ V.T) * (h > 0)) + 0.001 * W
        dv = h.T @ residual + 0.001 * V
        W -= 0.10 * dw
        V -= 0.10 * dv
    assert np.isfinite(W).all() and np.isfinite(V).all()
    return (W, V), [
        len(y),
        int((y.max(1) > y.min(1)).sum()),
        *y.sum(0).astype(int).tolist(),
    ]


def route(book, flag, net, external=False):
    w = weights(book, external)
    x = features(book, w, flag)
    W, V = net
    if external:
        hidden = np.maximum([sum(x * col) for col in W.T], 0.0)
        score = np.array([sum(hidden * col) for col in V.T])
    else:
        score = np.maximum(x @ W, 0.0) @ V
    pick = int(np.argmax(score >= score.max() - 1e-12))
    return pick, score, w


def option(w, table):
    scores = b.totals(w, table)
    return max(range(len(scores)), key=lambda i: sum(max(v) for v in scores[i]))


def iterate(book, board, obs, service, net, main, alternate, arm):
    peer = arm == "direct"
    table = alternate if peer else main
    selected, z, paths = route(book, board.flag, net, peer)
    chosen = {"long": 0, "recent": 1, "solo": 2}.get(arm, selected)
    index = 0 if arm == "output" else option(paths[chosen], table)
    q = board.options[index]
    response = service.ask(arm, index)
    y = int(a.actual(board, a.recover(board.history), q, response))
    matrix = table[index, :, y]
    code = int(b.contract(paths[chosen], matrix).argmax())
    if arm == "residual":
        logits = np.exp(z - z.max())
        mix = logits / logits.sum()
        p = np.stack([probability(b.contract(w, matrix)) for w in paths])
        base = p[0]
        code = int(np.argmax(base + mix @ (p - base)))
    if arm == "erase":
        code = 0
    if arm == "opposite":
        code = a.select_code(board, a.recover(board.history), True)
    outputs = a.answers(board, code)
    restored = checks = 0
    if arm == "memory" and len(book.records) in (6, 12, 18):

        def verify(state):
            j, s, ws = route(book, board.flag, net)
            j0, r, controls = route(book, board.flag, net, True)
            assert ws == controls and ws[0] == state and j == j0
            np.testing.assert_allclose(s, r, atol=1e-11, rtol=0)
            act = option(ws[j], main)
            assert act == option(controls[j0], alternate)
            reply = a.answers(board, int(b.contract(ws[j], matrix).argmax()))
            assert reply == a.answers(
                board, int(b.contract(controls[j0], alternate[index, :, y]).argmax())
            )
            return act, reply

        restored = book.audit(verify)
        assert verify(book.w) == (index, outputs)
        checks = 1
    outcomes(book, obs, q.cell, y)
    return outputs, index, chosen, checks, restored


def validate(seed, k, counts, net):
    books = {key: b.Ledger(*b.estimate(counts[k % 2])) for key in ARMS}
    pending = []
    for board, obs, service in series(seed, 4, k):
        old = a.recover(board.history)
        main = b.project(books["memory"].law, board, obs, old)
        alt = b.expand(books["memory"].law, board, obs, old)
        np.testing.assert_array_equal(main, alt)
        outputs = {}
        select = {}
        routes = {}
        diag = {"revision": 0, "restored": 0}
        for key, book in books.items():
            outputs[key], select[key], routes[key], tested, changed = iterate(
                book, board, obs, service, net, main, alt, key
            )
            diag["revision"] += tested
            diag["restored"] += changed
        for obj in (select, outputs, routes):
            assert obj["memory"] == obj["direct"]
        assert service.receipts["memory"] == service.receipts["direct"]
        assert books["memory"].w == books["direct"].w
        for i, n in enumerate(("long", "recent", "solo")):
            diag[n] = int(routes["memory"] == i)
        pending.append((service, outputs, select, diag))
    rows = [
        (service.grade(outputs), select, outputs, diag)
        for service, outputs, select, diag in pending
    ]
    cut = split(seed, 4, k)
    row = a.summary(rows, ARMS)
    row["post"] = a.summary(rows[cut:], ARMS)
    return row


def batch(seed):
    counts = a.train(seed)
    net, training = fit(seed, counts)
    return {
        "training": training,
        "rows": [validate(seed, k, counts, net) for k in range(8)],
    }


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
