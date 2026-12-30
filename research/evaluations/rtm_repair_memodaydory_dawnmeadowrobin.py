"""Evaluate recurrent evidence for four mechanisms on one common intervention history."""

import json

import numpy as np
import rtm_repair_memodaydory_mossyharborfinch as c
import torch
from rtm_repair_memodaydory_mossyharborfinch import a, b, r

SEEDS = range(249701001, 249701005)
ARMS = ("memory", "direct", "instant", "full", "sharp", "plain", "zero", "reverse")


def components(f, external=False):
    k = sum(t <= len(f.events) for t in r.CUTS)
    if external:
        rows = [b.evidence(f.law, e) for e in f.events]
        base = b.posterior(f.prior, f.events, f.law)
        # Switch the two halves in the exhaustive enumerator to propagate the independent family too.
        swapped = r.unfold(f.prior[10:] + f.prior[:10], [v[10:] + v[:10] for v in rows])
        total = swapped[10:] + r.unfold(f.prior, rows)[10:]
    else:
        base = f.base
        total = c.both(f)
    stay = [(r.SCALE - 9 * k) * v for v in base]
    move = [v - u for v, u in zip(total, stay, strict=True)]
    assert min(move) >= 0 and total == c.both(f)
    by_group = [
        stay[:10] + 10 * [0],
        move[:10] + 10 * [0],
        10 * [0] + stay[10:],
        10 * [0] + move[10:],
    ]
    z = np.array(by_group, float)
    return z / z.sum()


def features(f, flag, event, z):
    (i, x), (j, y) = event
    likelihood = np.array(b.evidence(f.law, event), float) / float(f.law.sum(1)[0]) ** 2
    weight = z.sum(1)
    contribution = z @ likelihood
    post = contribution / contribution.sum()
    avg = contribution / np.where(weight > 0, weight, 1.0)
    cross = np.array([a.BITS[h, i] != a.BITS[h, j] for h in b.GROUPS] * 2)
    ones = np.ones(4)
    design = np.column_stack(
        (
            ones,
            [0, 0, 1, 1],
            [0, 1, 0, 1],
            ones * flag,
            ones * len(f.events) / a.N,
            ones * x,
            ones * y,
            weight,
            post,
            avg,
            z @ cross,
            post - weight,
        )
    )
    assert design.shape == (4, c.F)
    return design


def probe(f, board, obs):
    old = a.recover(board.history)
    table = b.project(f.law, board, obs, old)
    i = c.choose(c.adjust(c.both(f), None, None), table)
    return old, table, i


def collect(seed, block, k, counts):
    f = r.Filter(*c.sharpen(counts[k % 2]))
    x, m, pending = [], [], []
    for board, obs, service in r.release(seed, block, k):
        old, table, i = probe(f, board, obs)
        event = r.receipt(board, old, obs, i, service.ask("train", i))
        z = components(f)
        x.append(features(f, board.flag, event, z))
        mat = z @ table[i, :, event[1][1]]
        m.append(mat / mat.sum())
        pending.append(
            (service, {code: a.answers(board, code) for code in range(4)}, {}, {})
        )
        f.observe(event)
    targets = np.array(
        [[int(all(t[j])) for j in range(4)] for t, *_ in b.grade(pending)]
    )
    assert np.all(targets.sum(1) == 1)
    return np.stack(x), np.stack(m), targets


def samples(seed, counts):
    rows = [collect(seed, t, k, counts) for t in range(4) for k in range(8)]
    return tuple(
        torch.tensor(np.stack(z, axis=1), dtype=torch.float64)
        for z in zip(*rows, strict=True)
    )


def replay(f, flag, net):
    ref = r.Filter(f.law, f.prior)
    h = np.zeros((4, c.H))
    for event in f.events:
        x = features(ref, flag, event, components(ref))
        h = c.update(h, x, net)
        ref.observe(event)
    assert ref.state() == f.state()
    return h


def decode(h, net, z, board, mat, sign=1):
    gates = np.exp(sign * (h @ net[2]))
    # Group then read out. The external control instead weights every individual partition first.
    return c.prediction(board, gates, z @ mat)


def inspect(f, net, board, event, matrix):
    z = components(f, True)
    h = c.update(replay(f, board.flag, net), features(f, board.flag, event, z), net)
    return c.prediction(board, np.exp(h @ net[2]) @ z, matrix)


class Timeline:
    def __init__(self, count, net, instant):
        self.f = r.Filter(*c.sharpen(count))
        self.soft = r.Filter(*b.estimate(count))
        self.net = net
        self.instant = instant
        self.h = np.zeros((4, c.H))

    def step(self, board, obs, service):
        f = self.f
        old, table, i = probe(f, board, obs)
        alt = b.expand(f.law, board, obs, old)
        np.testing.assert_array_equal(table, alt)
        z = components(f)
        np.testing.assert_array_equal(z, components(f, True))
        event = r.receipt(board, old, obs, i, service.ask("same", i))
        x = features(f, board.flag, event, z)
        bit = event[1][1]
        mat = table[i, :, bit]
        self.h = c.update(self.h, x, self.net)
        normal = c.update(self.h, x, self.instant, False)
        reset = c.update(self.h, x, self.net, False)
        out = {
            "memory": decode(self.h, self.net, z, board, mat),
            "direct": inspect(f, self.net, board, event, alt[i, :, bit]),
            "instant": decode(normal, self.instant, z, board, mat),
            "full": c.prediction(board, z.sum(0), mat),
            "sharp": r.predict(board, f.w, mat),
            "plain": r.predict(board, self.soft.w, mat),
            "zero": decode(reset, self.net, z, board, mat),
            "reverse": decode(self.h, self.net, z, board, mat, -1),
        }
        assert out["memory"] == out["direct"]
        checked = len(f.events) in (6, 12, 18)

        def read(state):
            return inspect(state, self.net, board, event, mat)

        changed = f.audit(len(f.events) // 2, read) if checked else 0
        if checked:
            assert read(f) == out["memory"]
            np.testing.assert_array_equal(
                self.h, c.update(replay(f, board.flag, self.net), x, self.net)
            )
        f.observe(event)
        self.soft.observe(event)
        assert f.rows[-1] == mat.sum(1).tolist()
        return (
            out,
            {arm: i for arm in ARMS},
            {
                "revision": int(checked),
                "restored": changed,
                "decoding": int(out["memory"] != out["full"]),
            },
        )


def validate(seed, k, counts, net, instant):
    model = Timeline(counts[k % 2], net, instant)
    pending = []
    for board, obs, service in r.release(seed, 4, k):
        pending.append((service, *model.step(board, obs, service)))
    return r.summarize(b.grade(pending), ARMS, r.split(seed, 4, k))


@torch.enable_grad()
def fit(data, initial, carry):
    params = [torch.tensor(w, dtype=torch.float64, requires_grad=True) for w in initial]
    first = [torch.zeros_like(p) for p in params]
    second = [torch.zeros_like(p) for p in params]
    for j in range(1, c.STEPS + 1):
        loss, _, _ = c.forward(data, params, carry)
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
        loss, hidden, prob = c.forward(data, params, carry)
    net = tuple(p.detach().numpy() for p in params)
    x, m, y = (d.numpy() for d in data)
    # Independent numerical check of the learned layer and the training observation window.
    h = np.zeros((x.shape[1], x.shape[2], c.H))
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


def batch(seed):
    counts = a.train(seed)
    data = samples(seed, counts)
    initial = c.init(seed)
    net, t = fit(data, initial, True)
    instant, u = fit(data, initial, False)
    return {
        "training": [t, u],
        "rows": [validate(seed, k, counts, net, instant) for k in range(8)],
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
