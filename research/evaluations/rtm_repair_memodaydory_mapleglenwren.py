"""Learned trust inside a selective composition layer with certified and speculative exits."""

import json

import numpy as np
import rtm_repair_memodaydory_willowgrovefinch as z
import torch
from rtm_repair_memodaydory_willowgrovefinch import a, m, r, v

SEEDS = range(250701001, 250701005)
ARMS = (
    "memory",
    "direct",
    "exact",
    "analytic",
    "plainhard",
    "instant",
    "zero",
    "opposite",
    "now",
)
WIDTH = 8
DIM = 14


def inputs(flag, mat, state):
    w = state.sum(0)
    joint = w[:, None] * mat
    joint /= joint.sum()
    ev = mat.sum(1)
    x = np.array(
        [
            1.0,
            flag,
            w[1],
            ev[1],
            joint[1].sum(),
            np.log(ev[1] / ev[0]) / 5,
            *mat.flatten(),
        ]
    )
    assert x.shape == (DIM,) and np.isfinite(x).all()
    return x, joint.flatten()


def request(prior, board, scout, service):
    old = m.recover(board.history)
    z = scout.cell
    x = int(m.decode(scout, service.first("same", True)) ^ old[z])
    mass = prior * (a.BITS[:, z] == x)
    # The second reading is the change bit XOR the unobserved correction.
    index = int(
        np.abs(
            mass.sum() - 2 * (mass @ a.BITS[:, [q.cell for q in board.options]])
        ).argmax()
    )
    q = board.options[index]
    y = int(m.decode(q, service.second("same", index)) ^ old[q.cell])
    label = sum(
        (a.BITS[:, t.cell] ^ old[t.cell]) << (1 - j) for j, t in enumerate(board.final)
    )
    counts = np.zeros((2, 4), int)
    np.add.at(counts, (a.BITS[:, q.cell] ^ y, label), mass)
    assert counts.sum() == mass.sum() and min(counts.sum(1)) > 0
    return index, counts / counts.sum()


def collect(seed, block, k, counts):
    state = z.start()
    prior = z.law(counts[k % 2])
    pending = []
    for board, scout, s in z.release(seed, block, k):
        _, mat = request(prior, board, scout, s)
        x, p = inputs(board.flag, mat, state)
        out, pool = z.output_map(board)
        guesses = {i: out[int(row.argmax())] for i, row in enumerate(pool)}
        pending.append((x, p, s, guesses))
        state = z.advance(state, mat.sum(1), len(pending) - 1)
    y = []
    for _, _, s, guesses in pending:
        correct = s.grade(guesses)
        y.append([int(all(correct[i])) for i in range(8)])
    x, p = zip(*[(x, p) for x, p, _, _ in pending], strict=True)
    return np.stack(x), np.stack(p), np.array(y)


def samples(seed, counts):
    batches = [collect(seed, block, k, counts) for block in range(4) for k in range(8)]
    return tuple(
        torch.tensor(np.stack(col, axis=1), dtype=torch.float64)
        for col in zip(*batches, strict=True)
    )


def init(seed):
    rng = a.stream(seed, 10, 0)
    return [
        rng.normal(0, 0.15, size=dim)
        for dim in [(DIM, WIDTH), (WIDTH, WIDTH), (WIDTH,)]
    ]


def forward(data, params, carry):
    x, p, y = data
    A, B, C = params
    h = torch.zeros((x.shape[1], WIDTH), dtype=x.dtype)
    corrections = []
    for row in x:
        h = torch.tanh(row @ A + (h * carry) @ B)
        corrections.append(h @ C)
    odds = torch.exp(torch.stack(corrections))[..., None]
    scores = torch.cat((p[..., :4], p[..., 4:] * odds), -1)
    prob = scores / scores.sum(-1, keepdim=True)
    hit = (prob * y).sum(-1)
    assert (hit > 0).all()
    return -torch.log(hit).mean(), prob


@torch.enable_grad()
def fit(data, initial, carry):
    params = [torch.tensor(w, dtype=torch.float64, requires_grad=True) for w in initial]
    moment = [torch.zeros_like(p) for p in params]
    power = [torch.zeros_like(p) for p in params]
    for j in range(1, 41):
        loss, _ = forward(data, params, carry)
        assert loss.isfinite().item()
        loss.backward()
        with torch.no_grad():
            for p, u, w in zip(params, moment, power, strict=True):
                g = p.grad + 0.0005 * p
                u.mul_(0.9).add_(g, alpha=0.1)
                w.mul_(0.999).addcmul_(g, g, value=0.001)
                p.addcdiv_(
                    u / (1 - 0.9**j), (w / (1 - 0.999**j)).sqrt() + 1e-8, value=-0.025
                )
                p.grad = None
    with torch.no_grad():
        _, prob = forward(data, params, carry)
    net = tuple(p.detach().numpy() for p in params)
    x, p, _ = (d.numpy() for d in data)
    h = np.zeros((x.shape[1], WIDTH))
    rows = []
    for f, base in zip(x, p, strict=True):
        h = np.tanh(f @ net[0] + (h * carry) @ net[1])
        rows.append(adjust(base, h @ net[2]))
    np.testing.assert_allclose(np.stack(rows), prob.numpy(), rtol=0, atol=1e-11)
    return net


def adjust(p, value):
    score = p.copy()
    score[..., 4:] *= np.exp(np.asarray(value)[..., None])
    return score / score.sum(-1, keepdims=True)


def transform(x, h, net):
    u = np.tanh(x @ net[0] + h @ net[1])
    return u, float(u @ net[2])


def compute(board, j):
    mode, code = divmod(int(j), 4)
    values = []
    for i, q in enumerate(board.final):
        order = (code >> (1 - i)) & 1
        mid, end = m.path(q, order)
        carry = z.correction(q, order, mid) if mode else 0
        values.append(int(end.timestamp()) + carry)
    return tuple(values)


def execute(board, p, threshold=None):
    assert abs(p.sum() - 1) < 1e-11 and p.min() >= 0
    # A speculative exit may disagree with the full sum. A strict gap certificate cannot.
    order = np.argsort(-p, kind="stable")
    masses = {}
    remaining = 1.0
    n = 0
    for j in order:
        if p[j] == 0:
            break
        pair = compute(board, j)
        masses[pair] = masses.get(pair, 0.0) + p[j]
        remaining -= p[j]
        n += 1
        if n == 1 and threshold is not None and p[j] >= threshold:
            return pair, n
        values = sorted(masses.values(), reverse=True)
        gap = values[0] - (values[1] if len(values) > 1 else 0.0)
        if gap > remaining + 1e-12:
            break
    best = max(masses.values())
    return min(key for key, val in masses.items() if val >= best - 1e-12), n


def external_read(board, p, threshold):
    if threshold and p.max() >= threshold:
        pos = int(p.argmax())
        code = pos % 4
        return tuple(
            z.pair(q, pos // 4)[(code >> (1 - j)) & 1]
            for j, q in enumerate(board.final)
        )
    out, pool = z.output_map(board)
    return z.choose(out, pool, p)


def replay(flag, history, net):
    h = np.zeros(WIDTH)
    state = z.start()
    for n, mat in enumerate(history):
        x, _ = inputs(flag, mat, state)
        h, _ = transform(x, h, net)
        state = z.advance(state, mat.sum(1), n)
    return state, h


def audit(board, mat, history, net, state, h):
    def read():
        s, cell = replay(board.flag, history, net)
        np.testing.assert_allclose(
            s, z.external([raw.sum(1) for raw in history]), rtol=0, atol=1e-12
        )
        x, p = inputs(board.flag, mat, s)
        _, corr = transform(x, cell, net)
        answer = execute(board, adjust(p, corr), 0.45)
        return s.tobytes(), cell.tobytes(), answer

    original = read()
    assert original[:2] == (state.tobytes(), h.tobytes())
    i = len(history) // 2
    initial = history[i]
    checks = []
    for value in (initial[::-1], initial, initial[::-1], initial):
        history[i] = value
        checks.append(read())
    assert checks[0] == checks[2] and checks[1] == checks[3] == original
    return int(checks[0][2][0] != original[2][0])


class Timeline:
    def __init__(self, net, instant):
        self.net = net
        self.instant = instant
        self.state = z.start()
        self.h = np.zeros(WIDTH)
        self.history = []

    def step(self, board, mat):
        x, p = inputs(board.flag, mat, self.state)
        h, value = transform(x, self.h, self.net)
        _, current = transform(x, np.zeros(WIDTH), self.instant)
        _, reset = transform(x, np.zeros(WIDTH), self.net)
        adjusted = adjust(p, value)
        answer, n = execute(board, adjusted, 0.45)
        exact, e = execute(board, adjusted)
        analytic, k = execute(board, p)
        plain, u = execute(board, p, 0.45)
        assert exact == external_read(board, adjusted, None)
        assert analytic == external_read(board, p, None)
        # Reconstruct the same operation externally, from the full recorded stream.
        state, other = replay(board.flag, self.history, self.net)
        xx, prior = inputs(board.flag, mat, state)
        reconstructed, delta = transform(xx, other, self.net)
        np.testing.assert_array_equal(reconstructed, h)
        direct = external_read(board, adjust(prior, delta), 0.45)
        assert direct == answer
        outputs = {
            "memory": answer,
            "direct": direct,
            "exact": exact,
            "analytic": analytic,
            "plainhard": plain,
            "instant": execute(board, adjust(p, current), 0.45)[0],
            "zero": execute(board, adjust(p, reset), 0.45)[0],
            "opposite": execute(board, adjust(p, -value), 0.45)[0],
            "now": execute(board, mat.flatten())[0],
        }
        test = len(self.history) in (6, 12, 18)
        changed = (
            audit(board, mat, self.history, self.net, self.state, self.h) if test else 0
        )
        diag = {
            "revision": int(test),
            "restored": changed,
            "read": n,
            "exact": e,
            "analytic": k,
            "plainhard": u,
            "one": int(n == 1),
            "risk": int(0.45 <= adjusted.max() <= 0.5),
            "disagree": int(answer != exact),
        }
        assert n <= e
        self.state = z.advance(self.state, mat.sum(1), len(self.history))
        self.h = h
        self.history.append(mat)
        return outputs, diag


def validate(seed, k, counts, net, instant):
    prior = z.law(counts[k % 2])
    model = Timeline(net, instant)
    pending = []
    for board, scout, s in z.release(seed, 4, k):
        i, mat = request(prior, board, scout, s)
        outputs, diag = model.step(board, mat)
        pending.append((s, outputs, {n: i for n in ARMS}, diag))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    data = samples(seed, counts)
    initial = init(seed)
    net = fit(data, initial, True)
    instant = fit(data, initial, False)
    return [validate(seed, k, counts, net, instant) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
