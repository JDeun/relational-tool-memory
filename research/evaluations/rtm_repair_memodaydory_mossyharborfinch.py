"""A learned recurrent correction per relation that also determines the next probe."""

import json

import numpy as np
import rtm_repair_memodaydory_snowfirchat as r
import torch
from rtm_repair_memodaydory_snowfirchat import a, b

SEEDS = range(249501001, 249501005)
ARMS = (
    "memory",
    "direct",
    "instant",
    "plain",
    "sharp",
    "full",
    "zero",
    "reverse",
    "output",
)
H = 8
F = 12
STEPS = 32


def features(book, flag, event):
    w = np.asarray(book.w, float)
    p = w / w.sum()
    u = np.asarray(book.prior, float)
    row = np.asarray(b.evidence(book.law, event), float)
    likelihood = row / float(book.law[0].sum()) ** 2
    (i, x), (j, y) = event
    cross = np.array([a.BITS[h, i] != a.BITS[h, j] for h in b.GROUPS] * 2)
    share = np.arange(20) >= 10
    change = np.array([0] * 10 + book.moved, float) / w.sum()
    z = np.ones(20)
    vec = np.column_stack(
        (
            z,
            share,
            cross,
            z * flag,
            z * x,
            z * y,
            z * (len(book.events) / a.N),
            u / u.max(),
            p,
            change,
            np.log(likelihood) / 5,
            likelihood,
        )
    )
    assert vec.shape == (20, F) and np.isfinite(vec).all()
    return vec


def choose(weight, table):
    t = np.einsum("j,ijyk->iyk", weight, table)
    score = t.max(2).sum(1)
    return int(np.argmax(score >= score.max() - score.max() * 1e-12))


def adjust(w, h, net, sign=1):
    weight = np.asarray(w, float)
    weight /= weight.sum()
    if net is not None:
        z = h @ net[2] * sign
        weight *= np.exp(z - z.max())
        weight /= weight.sum()
    return weight


def prediction(board, p, matrix):
    v = p @ matrix
    i = int(np.argmax(v >= v.max() - v.max() * 1e-12))
    return a.answers(board, i)


def collect(seed, block, k, counts):
    book = r.Filter(*b.estimate(counts[k % 2]))
    x, m, pending = [], [], []
    for board, obs, service in r.release(seed, block, k):
        old = a.recover(board.history)
        table = b.project(book.law, board, obs, old)
        w = adjust(book.w, None, None)
        i = choose(w, table)
        event = r.receipt(board, old, obs, i, service.ask("train", i))
        x.append(features(book, board.flag, event))
        mat = table[i, :, event[1][1]]
        scaled = w[:, None] * mat
        m.append(scaled / scaled.sum())
        pending.append(
            (service, {code: a.answers(board, code) for code in range(4)}, {}, {})
        )
        book.observe(event)
    # Four possible terminal classes for the one observed receipt. No alternative probe labels.
    targets = np.array(
        [[int(all(t[i])) for i in range(4)] for t, *_ in b.grade(pending)]
    )
    assert np.all(targets.sum(1) == 1)
    return np.stack(x), np.stack(m), targets


def samples(seed, counts):
    data = [collect(seed, t, k, counts) for t in range(4) for k in range(8)]
    return tuple(
        torch.tensor(np.stack(rows, axis=1), dtype=torch.float64)
        for rows in zip(*data, strict=True)
    )


def init(seed):
    g = a.stream(seed, 10, 0)
    return [g.normal(0, 0.18, shape) for shape in [(F, H), (H, H), (H,)]]


def forward(data, params, carry):
    x, m, y = data
    U, V, R = params
    h = torch.zeros((*x.shape[1:3], H), dtype=x.dtype)
    out = []
    hidden = []
    for step in x:
        h = torch.tanh(step @ U + (h * carry) @ V)
        hidden.append(h)
        out.append(h @ R)
    mass = (m * torch.stack(out).exp().unsqueeze(-1)).sum(-2)
    prob = mass / mass.sum(-1, keepdim=True)
    loss = -torch.log((prob * y).sum(-1)).mean()
    return loss, torch.stack(hidden), prob


@torch.enable_grad()
def fit(data, initial, carry):
    params = [torch.tensor(w, dtype=torch.float64, requires_grad=True) for w in initial]
    first = [torch.zeros_like(p) for p in params]
    second = [torch.zeros_like(p) for p in params]
    for j in range(1, STEPS + 1):
        loss, _, _ = forward(data, params, carry)
        assert loss.isfinite().item()
        loss.backward()
        with torch.no_grad():
            for p, m, v in zip(params, first, second, strict=True):
                g = p.grad + 0.0005 * p
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                p.addcdiv_(
                    m / (1 - 0.9**j), (v / (1 - 0.999**j)).sqrt() + 1e-8, value=-0.025
                )
                p.grad = None
    with torch.no_grad():
        loss, hidden, prob = forward(data, params, carry)
    net = tuple(p.detach().numpy() for p in params)
    x, m, y = (d.numpy() for d in data)
    # Independent numerical check of the learned layer and the training observation window.
    h = np.zeros((x.shape[1], 20, H))
    cells = []
    for row in x:
        h = np.tanh(row @ net[0] + (h * carry) @ net[1])
        cells.append(h)
    cells = np.stack(cells)
    np.testing.assert_allclose(cells, hidden.numpy(), rtol=0, atol=1e-11)
    mass = (m * np.exp(cells @ net[2])[..., None]).sum(-2)
    np.testing.assert_allclose(
        mass / mass.sum(-1, keepdims=True), prob.numpy(), rtol=0, atol=1e-11
    )
    return net, [int(y.sum()), int((y.argmax(-1) == mass.argmax(-1)).sum())]


def sharpen(count):
    law, prior = b.estimate(count)
    triple = a.BITS.sum(1) == 3
    observed = (count - 1) * triple
    if observed.sum() > 0:
        slot = next(
            i for i, g in enumerate(b.GROUPS) if observed[g] + observed[63 - g] > 0
        )
        assert (
            observed[b.GROUPS[slot]] + observed[63 - b.GROUPS[slot]] == observed.sum()
        )
        prior = [int(j % 10 == slot) for j in range(20)]
    return law, prior


def both(book):
    # Even independent services can change terminal correlations. Their observed likelihood is common.
    k = sum(len(book.rows) >= t for t in r.CUTS)
    total = sum(book.base[:10])
    return [(r.SCALE - 9 * k) * v + k * (total - v) for v in book.base[:10]] + book.w[
        10:
    ]


def update(h, x, net, carry=True):
    return np.tanh(x @ net[0] + (h * carry) @ net[1])


def replay(book, net, flag):
    trace = r.Filter(book.law, book.prior)
    h = np.zeros((20, H))
    for event in book.events:
        x = features(trace, flag, event)
        trace.observe(event)
        h = update(h, x, net)
    assert trace.state() == book.state()
    return h


def check(book, board, table, net, event, matrix):
    h = replay(book, net, board.flag)
    i = choose(adjust(book.direct(), h, net), table)
    h = update(h, features(book, board.flag, event), net)
    answer = prediction(board, adjust(book.w, h, net), matrix)
    return i, answer


class Route:
    def __init__(self, arm, count, net):
        self.arm = arm
        self.net = net
        self.h = np.zeros((20, H))
        self.book = r.Filter(
            *(sharpen(count) if arm in ("sharp", "full") else b.estimate(count))
        )

    def step(self, board, obs, service, table, old):
        arm, book, net = self.arm, self.book, self.net
        if arm == "direct":
            h = replay(book, net, board.flag)
            w = book.direct()
        else:
            h = self.h
            w = both(book) if arm == "full" else book.w
        sign = -1 if arm == "reverse" else 1
        keep = arm not in ("zero", "instant")
        before = net if keep and arm != "output" else None
        i = choose(adjust(w, h, before, sign), table)
        event = r.receipt(board, old, obs, i, service.ask(arm, i))
        matrix = table[i, :, event[1][1]]
        if net is not None:
            self.h = update(h, features(book, board.flag, event), net, keep)
        answer = prediction(board, adjust(w, self.h, net, sign), matrix)
        diag = {}
        if arm == "memory":
            test = len(book.events) in (6, 12, 18)

            def read(state):
                return check(state, board, table, net, event, matrix)

            changed = book.audit(len(book.events) // 2, read) if test else 0
            if test:
                assert read(book) == (i, answer)
                np.testing.assert_array_equal(
                    self.h,
                    update(
                        replay(book, net, board.flag),
                        features(book, board.flag, event),
                        net,
                    ),
                )
            diag = {
                "revision": int(test),
                "restored": changed,
                "decoding": int(
                    answer != prediction(board, adjust(w, None, None), matrix)
                ),
                "routing": int(i != choose(adjust(w, None, None), table)),
            }
        book.observe(event)
        return i, answer, diag


def validate(seed, k, counts, active, instant):
    routes = {
        n: Route(
            n,
            counts[k % 2],
            None
            if n in ("plain", "sharp", "full")
            else instant
            if n == "instant"
            else active,
        )
        for n in ARMS
    }
    pending = []
    for board, obs, service in r.release(seed, 4, k):
        old = a.recover(board.history)
        law = routes["memory"].book.law
        table = b.project(law, board, obs, old)
        alt = b.expand(law, board, obs, old)
        np.testing.assert_array_equal(table, alt)
        outputs, choices, diag = {}, {}, {}
        for arm, route in routes.items():
            choices[arm], outputs[arm], d = route.step(
                board, obs, service, alt if arm == "direct" else table, old
            )
            diag.update(d)
        assert (
            outputs["memory"] == outputs["direct"]
            and service.receipts["memory"] == service.receipts["direct"]
        )
        assert routes["memory"].book.w == routes["direct"].book.direct()
        np.testing.assert_array_equal(routes["memory"].h, routes["direct"].h)
        pending.append((service, outputs, choices, diag))
    rows = [(s.grade(o), z, o, d) for s, o, z, d in pending]
    return r.summarize(rows, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = a.train(seed)
    data = samples(seed, counts)
    initial = init(seed)
    active, t = fit(data, initial, True)
    instant, u = fit(data, initial, False)
    return {
        "training": [t, u],
        "rows": [validate(seed, k, counts, active, instant) for k in range(8)],
    }


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
