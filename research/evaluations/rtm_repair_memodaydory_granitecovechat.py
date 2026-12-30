"""Learn conditional mode transitions and reduce calendar paths to exact return classes."""

import json
from functools import lru_cache

import numpy as np
import rtm_repair_memodaydory_mapleglenwren as d
import rtm_repair_memodaydory_willowgrovefinch as z
import torch
from rtm_repair_memodaydory_willowgrovefinch import a, m, r, v

SEEDS = range(250901001, 250901005)
ARMS = ("memory", "direct", "blind", "known", "constant", "reverse", "now")
TRUE = np.array([0.04, 0.80])
HIGH = np.array([[int(h ^ (t >= cut)) for h, cut in z.PATHS] for t in range(25)])


def polarity(q):
    diff = q.local + a.DAY
    gap = diff.utcoffset() - q.local.utcoffset()
    assert gap.total_seconds() != 0 and q.local.hour == 0
    return int(gap.total_seconds() > 0)


@lru_cache(maxsize=8192)
def kind(q):
    if q.local.hour == 12:
        return 2
    return int((q.local + a.DAY).utcoffset() != q.local.utcoffset())


def class_bit(q, mode, order):
    return (order, mode ^ order, mode * (1 - order))[kind(q)]


def compact(board, p):
    groups = {}
    for j, mass in enumerate(p.reshape(-1)):
        code = j % 4
        tag = tuple(
            class_bit(q, j // 4, (code >> (1 - i)) & 1)
            for i, q in enumerate(board.final)
        )
        value, slot = groups.get(tag, (0.0, j))
        groups[tag] = (value + mass, slot)
    best = max(x for x, _ in groups.values())
    live = [j for x, j in groups.values() if x >= best - 1e-12]
    return min(d.compute(board, j) for j in live), len(live)


def release(seed, block, k):
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    for i in range(24):
        old, now = a.draw(rw, k % 2, links)
        history = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, *other = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        options = tuple(z.make(right, j, (2018, 2020), a.TRAIN, 1) for j in other)
        final = tuple(z.make(last, j, (2020, 2026), a.TEST, 2) for j in (x, y))
        keys = [(int(t), mode) for t in now]
        service = v.Endpoint(z.Clock, None, keys, scout, options, final)
        yield a.Board(k % 2, history, options, final), scout, service
        selected = service.calls["same"][1][0]
        orientation = (k // 2 % 2) ^ int(k >= 4 and i + 1 >= cut)
        if flip.random() < TRUE[orientation ^ polarity(options[selected])]:
            mode ^= 1


def collect(seed, block, k, counts):
    prior = z.law(counts[k % 2])
    calls = []
    for board, scout, s in release(seed, block, k):
        i, mat, choices, pool, _ = z.request(prior, board, scout, s)
        y = {j: choices[int(row.argmax())] for j, row in enumerate(pool)}
        calls.append((s, y, mat, polarity(board.options[i])))
    values = []
    for s, y, mat, sign in calls:
        correct = s.grade(y)
        values.append(
            (
                mat,
                sign,
                np.array([int(all(correct[j])) for j in range(8)]).reshape(2, 4),
            )
        )
    return tuple(np.stack(column) for column in zip(*values, strict=True))


def samples(seed, counts):
    rows = [collect(seed, t, k, counts) for t in range(4) for k in range(8)]
    return tuple(
        torch.tensor(np.stack(c, axis=1), dtype=torch.float64)
        for c in zip(*rows, strict=True)
    )


def loss(data, params, active):
    mass, sign, label = data
    probs = params.sigmoid()
    index = torch.tensor(HIGH[1:], dtype=torch.long)[:, None, :] ^ (
        sign.long()[:, :, None] * int(active)
    )
    rates = probs[index].unsqueeze(-1)
    state = torch.tensor(z.start(), dtype=mass.dtype).unsqueeze(0)
    rows = []
    for t, mat in enumerate(mass):
        joint = state.sum(1)[:, :, None] * mat
        hit = (joint * label[t]).sum((1, 2)) / joint.sum((1, 2))
        rows.append(hit)
        post = state * mat.sum(-1)[:, None, :]
        rate = rates[t]
        state = (post * (1 - rate) + post.flip(-1) * rate) / post.sum(
            (1, 2), keepdim=True
        )
    return -torch.stack(rows).log().mean()


@torch.enable_grad()
def fit(data, active):
    u = np.array([0.15, 0.65])
    params = torch.tensor(np.log(u / (1 - u)), dtype=torch.float64, requires_grad=True)
    m1 = torch.zeros_like(params)
    m2 = torch.zeros_like(params)
    for j in range(1, 81):
        l = loss(data, params, active)
        assert l.isfinite().item()
        l.backward()
        with torch.no_grad():
            g = params.grad
            m1.mul_(0.9).add_(g, alpha=0.1)
            m2.mul_(0.999).addcmul_(g, g, value=0.001)
            params.addcdiv_(
                m1 / (1 - 0.9**j), (m2 / (1 - 0.999**j)).sqrt() + 1e-8, value=-0.06
            )
            params.grad = None
    return params.detach().sigmoid().numpy()


def step(state, ev, n, flip, rates):
    post = state * ev
    prob = rates[HIGH[n + 1] ^ flip][:, None]
    return (post * (1 - prob) + post[:, ::-1] * prob) / post.sum()


def external(history, rates):
    state = z.start()
    for i, (ev, flip) in enumerate(history):
        rho = rates[HIGH[i + 1] ^ flip]
        trans = np.stack((1 - rho, rho, rho, 1 - rho), 1).reshape(-1, 2, 2)
        state = np.einsum("hi,hij->hj", state * ev, trans)
    return state / state.sum()


def audit(history, state, rates, board, mat):
    def read(s):
        return compact(board, z.posterior(s, mat))[0]

    n = len(history) // 2
    e, sign = history[n]
    results = []
    for v0 in (e[::-1], e, e[::-1], e):
        history[n] = (v0, sign)
        f = z.start()
        for i, (ev, q) in enumerate(history):
            f = step(f, ev, i, q, rates)
        np.testing.assert_allclose(f, external(history, rates), atol=1e-12, rtol=0)
        results.append((f.tobytes(), read(f)))
    assert results[0] == results[2] and results[1] == results[3] == (
        state.tobytes(),
        read(state),
    )
    return int(results[0][1] != results[1][1])


def validate(seed, k, counts, net, blind):
    rules = {
        "memory": net,
        "known": TRUE,
        "blind": blind,
        "constant": TRUE,
        "reverse": net,
    }
    states = {name: z.start() for name in rules}
    prior = z.law(counts[k % 2])
    history = []
    pending = []
    for board, scout, s in release(seed, 4, k):
        i, mat, choices, pool, _ = z.request(prior, board, scout, s)
        sign = polarity(board.options[i])
        weights = {name: z.posterior(f, mat) for name, f in states.items()}
        weights["now"] = mat
        out = {}
        for name, p in weights.items():
            out[name], _ = compact(board, p)
            assert out[name] == z.choose(choices, pool, p)
        other = external(history, net)
        np.testing.assert_allclose(other, states["memory"], atol=1e-12, rtol=0)
        out["direct"] = z.choose(choices, pool, z.posterior(other, mat))
        assert out["memory"] == out["direct"]
        test = len(history) in (6, 12, 18)
        changed = audit(history, states["memory"], net, board, mat) if test else 0
        diag = {
            "revision": int(test),
            "restored": changed,
            "representatives": compact(board, weights["memory"])[1],
        }
        e = mat.sum(1)
        for name, rates in rules.items():
            flip = 0 if name in ("blind", "constant") else sign
            if name == "reverse":
                flip = 1 - flip
            states[name] = step(states[name], e, len(history), flip, rates)
        history.append((e, sign))
        pending.append((s, out, {key: i for key in ARMS}, diag))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    data = samples(seed, counts)
    net = fit(data, True)
    blind = fit(data, False)
    return {
        "params": [net.tolist(), blind.tolist()],
        "rows": [validate(seed, k, counts, net, blind) for k in range(8)],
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
