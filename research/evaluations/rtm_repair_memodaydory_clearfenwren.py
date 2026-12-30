"""Posterior feedback with a score-only upper bound under a common observation policy."""

import json

import numpy as np
import rtm_repair_memodaydory_mistleaflark as h
import torch
from rtm_repair_memodaydory_mistleaflark import a, f, m, r, t, v

SEEDS = range(253701001, 253701005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "linear",
    "shared",
    "blind",
    "opposite",
    "late",
    "now",
)
GRID = np.array([(i, j, 16 - i - j) for i in range(17) for j in range(17 - i)]) / 16


@torch.enable_grad()
def train(traces, linear, steps=32):
    streams = list(map(h.encode, traces))
    target = torch.tensor(
        np.stack([[1 - 2 * p for _, p in h.exact(s)] for s in streams], 1),
        dtype=torch.float64,
    )
    x = torch.tensor(
        np.stack([[m[0].sum() - m[1].sum() for m, _, _ in s] for s in streams], 1),
        dtype=torch.float64,
    )
    bit = torch.tensor(
        np.stack([[1 - 2 * b for _, _, b in s] for s in streams], 1),
        dtype=torch.float64,
    )
    params = torch.tensor(
        [0.16, 0.76, -0.5, 2.0], dtype=torch.float64, requires_grad=True
    )
    first = torch.zeros_like(params)
    second = torch.zeros_like(first)
    for step in range(1, steps + 1):
        u, w, b, c = params.unbind()
        mem = x.new_zeros((len(streams), 3))
        prev = mem[:, 0]
        key = torch.zeros_like(mem)
        means = []
        for n, y in enumerate(x):
            pred = prev * (u + w * (mem * key).sum(1)).tanh()
            means.append(pred)
            posterior = (y + pred) / (1 + y * pred)
            old = c.sigmoid() * mem
            error = prev * posterior - u
            if not linear:
                error = error - (key * old).sum(1)
            mem = old + (b.sigmoid() / 3) * key * error[:, None]
            key = torch.cat([bit[n, :, None], key[:, :2]], 1)
            prev = posterior
        loss = (torch.stack(means) - target).square().mean()
        assert loss.isfinite()
        loss.backward()
        with torch.no_grad():
            g = params.grad
            first.mul_(0.9).add_(g, alpha=0.1)
            second.mul_(0.999).addcmul_(g, g, value=0.001)
            params.addcdiv_(
                first / (1 - 0.9**step),
                (second / (1 - 0.999**step)).sqrt() + 1e-8,
                value=-0.06,
            )
            params.grad = None
    return params.detach().numpy().copy()


def predict(stream, coef, rule):
    u, w, b, c = coef
    rate = 1 / (3 * (1 + np.exp(-b)))
    decay = 1 / (1 + np.exp(-c))
    mem = np.zeros(3)
    key = np.zeros(3)
    prev = 0.0
    out = []
    for mat, pool, bit in stream:
        gain = 0 if rule == "blind" else -w if rule == "opposite" else w
        pred = prev * np.tanh(u + gain * (mem @ key))
        mu = mat[0].sum() - mat[1].sum()
        if rule == "late":
            post = mu
            mass = mat.ravel() @ pool
            delta = (mat * np.array([[1], [-1]])).ravel() @ pool
            sign = np.divide(delta, mass, out=np.zeros_like(mass), where=mass > 0)
            q = mass * np.exp(np.arctanh(pred) * sign)
            q = q / q.sum()
        else:
            probs = h.probs(mat, (1 - pred) * 0.5)
            q = probs @ pool
            post = (
                probs[:4].sum() - probs[4:].sum()
                if rule == "ref"
                else (mu + pred) / (1 + mu * pred)
            )
        mem = h.write(mem, key, prev * post - u, rate, decay, rule)
        key = np.array([1 - 2 * bit, key[0], key[1]])
        prev = post
        out.append((f.rank(q), np.r_[mem, key, post], q))
    return out


def audit(stream, coef, orig):
    damaged = None
    for fault in (True, False, True, False):
        revised = [
            (m, p, b ^ int(fault and n in (3, 9, 15)))
            for n, (m, p, b) in enumerate(stream)
        ]
        path = predict(revised, coef, "normal")
        if fault and damaged is None:
            damaged = path
        for (j, s, q), (k, prior, score) in zip(
            path, damaged if fault else orig, strict=True
        ):
            assert (
                j == k
                and s.tobytes() == prior.tobytes()
                and q.tobytes() == score.tobytes()
            )
    return damaged


def validate(seed, k, counts, net, linear):
    trace = f.collect(seed, 4, k, counts)
    stream = h.encode(trace)
    paths = {
        name: predict(stream, net, rule)
        for name, rule in zip(
            ("memory", "direct", "blind", "opposite", "late", "shared"),
            ("normal", "ref", "blind", "opposite", "late", "sum"),
            strict=True,
        )
    }
    paths["linear"] = predict(stream, linear, "sum")
    damaged = audit(stream, net, paths["memory"])
    direct = h.exact(stream)
    pending = []
    public = []
    for n, (board, s, i, mat, out, pool, sign, x) in enumerate(trace):
        j, state, q = paths["memory"][n]
        j2, other, q2 = paths["direct"][n]
        assert j == j2
        np.testing.assert_allclose(state, other, rtol=0, atol=1e-12)
        np.testing.assert_allclose(q, q2, rtol=0, atol=1e-12)
        scores = {name: seq[n][0] for name, seq in paths.items()}
        scores.update(analytic=direct[n][0], now=f.rank(mat.ravel() @ pool))
        answers = {key: out[u] for key, u in scores.items()}
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and j != damaged[n][0]),
            "feedback": int(abs(state[-1] - paths["late"][n][1][-1]) > 1e-10),
        }
        pending.append((s, answers, {key: i for key in ARMS}, diag))
        public.append(
            (
                board,
                s.scout.cell,
                board.options[i].cell,
                int(x[2]),
                int(x[3]),
                sign,
                out,
                pool,
                answers["analytic"],
                answers["memory"],
            )
        )
    result = v.finish(pending, ARMS, r.split(seed, 4, k))
    assert all(s.done for _, s, *_ in trace)
    return result, (counts, public)


def batch(seed):
    counts = m.train(seed, f.z.Clock)
    traces = f.streams(seed, counts)
    net = train(traces, False)
    linear = train(traces, True)
    return [validate(seed, k, counts, net, linear) for k in range(8)]


def payoff(out, prob):
    xs = sorted({x for x, _ in out})
    ys = sorted({y for _, y in out})
    joint = dict(zip(out, prob[: len(out)], strict=True))
    values = {}
    for x in xs:
        for y in ys:
            values[x, y] = np.array(
                [
                    sum(w for (i, _), w in joint.items() if i == x),
                    sum(w for (_, j), w in joint.items() if j == y),
                    joint.get((x, y), 0.0),
                ]
            )
    return values


def channel(count, flag):
    # Only called by the scoring pass. One observed triple identifies its complement.
    g = np.flatnonzero((a.BITS.sum(1) == 3) & (count > 1))
    assert len(g) > 0 and set(g) <= {g[0], 63 - g[0]}
    w = np.zeros(64, int)
    none, all_change, group, one = ((90, 6, 9, 1), (12, 12, 39, 3))[flag]
    w[0], w[-1] = none, all_change
    w[[g[0], 63 - g[0]]] = group
    w[a.BITS.sum(1) == 1] = one
    assert w.sum() == 120
    return w


def evaluate(counts, public):
    total = np.zeros(len(GRID))
    direct = np.zeros(3)
    candidate = np.zeros(3)
    best = np.zeros(3)
    state = t.start()
    history = []
    signs = []
    for n, (board, u, v0, x, y, bit, out, pool, base, answer) in enumerate(public):
        w = channel(counts[board.flag], board.flag) * (a.BITS[:, u] == x)
        old = m.recover(board.history)
        label = sum(
            (a.BITS[:, q.cell] ^ old[q.cell]) << (1 - j)
            for j, q in enumerate(board.final)
        )
        mass = np.zeros((2, 4))
        np.add.at(mass, (a.BITS[:, v0] ^ y, label), w)
        assert mass.sum() == w.sum() and min(mass.sum(1)) > 0
        np.testing.assert_allclose(state, t.external(history), atol=1e-12, rtol=0)
        p = h.probs(mass, t.mode(state)[1]) @ pool
        values = payoff(out, p)
        gains = np.stack(list(values.values())) - values[base]
        total += (gains @ GRID.T).max(0)
        best += gains.max(0)
        direct += values[base]
        candidate += values[answer]
        signs.append(bit)
        ev = mass.sum(1) / mass.sum()
        state = t.advance(state, ev, n, signs)
        history.append((ev, bit))
    assert np.all(total >= 0)
    assert np.all(GRID @ (candidate - direct) <= total + 1e-10)
    return {
        "upper": total.tolist(),
        "headroom": best.tolist(),
        "full": direct.tolist(),
        "small": candidate.tolist(),
    }


def study(seeds):
    torch.set_num_threads(1)
    finished = [batch(seed) for seed in seeds]
    # All model predictions and all service grades are fixed before this separate pass.
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [[row for row, _ in b] for b in finished],
        "ceiling": [[evaluate(*audit) for _, audit in b] for b in finished],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
