"""Three delayed writes, common answer certificates, and an exact catch-up ledger."""

import json

import numpy as np
import rtm_repair_memodaydory_pinecoveauk as f
import torch
from rtm_repair_memodaydory_pinecoveauk import a, m, r, t, v, z

SEEDS = range(253301001, 253301005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "fast",
    "blind",
    "opposite",
    "linear",
    "static",
    "late",
    "now",
)


def probs(mat, p):
    w = (mat * np.array([1 - p, p])[:, None]).ravel()
    return w / w.sum()


def bounds(lo, hi, ev):
    raw = np.array([lo, hi])
    q = raw * ev[1] / ((1 - raw) * ev[0] + raw * ev[1])
    corners = t.e.TRUE[:, None] + (1 - 2 * t.e.TRUE[:, None]) * q
    return float(corners.min()), float(corners.max())


def certify(mat, pool, lo, hi):
    j = None
    for x in (lo, hi):
        p = probs(mat, x) @ pool
        if f.gap(p) <= f.EPS + 1e-11:
            return None
        if j is not None and j != f.rank(p):
            return None
        j = f.rank(p)
    return j


def encode(rows):
    return [(mat, pool, sign) for _, _, _, mat, _, pool, sign, _ in rows]


def write(mem, key, target, rate, decay, rule):
    old = mem * decay
    if rule == "ref":
        return (np.eye(3) - rate * np.outer(key, key)) @ old + rate * target * key
    resid = target - (0.0 if rule == "sum" else key @ old)
    return old + rate * key * resid


def model(stream, coef, rule):
    u, w, beta, retain = coef
    rate = 1 / (3 * (1 + np.exp(-beta)))
    decay = 1 / (1 + np.exp(-retain))
    mem = np.zeros(3)
    key = np.zeros(3)
    old = 0.0
    rows = []
    for mat, pool, sign in stream:
        gain = 0 if rule == "blind" else -w if rule == "opposite" else w
        h = np.tanh(old * (u + gain * (mem @ key)))
        mode = (1 - h) * 0.5
        if rule == "late":
            evidence = mat.ravel() @ pool
            # Correct output scores after classes have been pooled.
            delta = (mat * np.array([[1], [-1]])).ravel() @ pool
            mean_sign = np.divide(
                delta, evidence, out=np.zeros_like(delta), where=evidence > 0
            )
            ans = evidence * np.exp(old * (u + gain * (mem @ key)) * mean_sign)
            scores = ans / ans.sum()
        else:
            scores = probs(mat, mode) @ pool
        ev = mat.sum(1)
        x = ev[0] - ev[1]
        mem = write(mem, key, old * x, rate, decay, rule)
        key = np.array([1 - 2 * sign, key[0], key[1]])
        old = x
        rows.append((scores, np.r_[mem, key, old], mode))
    return rows


@torch.enable_grad()
def train(traces, y, linear=False, steps=32):
    xs = [encode(s) for s in traces]
    mat = torch.tensor(
        np.stack([[row[0] for row in s] for s in xs], 1), dtype=torch.float64
    )
    signs = torch.tensor(
        np.stack([[1 - 2 * row[2] for row in s] for s in xs], 1), dtype=torch.float64
    )
    theta = torch.tensor(
        [0.16, 0.76, -0.5, 2.0], dtype=torch.float64, requires_grad=True
    )
    m1 = torch.zeros_like(theta)
    m2 = torch.zeros_like(theta)
    for j in range(1, steps + 1):
        u, w, beta, retain = theta.unbind()
        key = mat.new_zeros((len(traces), 3))
        mem = torch.zeros_like(key)
        prev = mem[:, 0]
        losses = []
        for n, X in enumerate(mat):
            h = (prev * (u + w * (mem * key).sum(1))).tanh()
            table = X * torch.stack((1 + h, 1 - h), 1).unsqueeze(-1)
            hit = (table.flatten(1) * y[n]).sum(1) / table.sum((1, 2))
            losses.append(-hit.log().mean())
            x = X[:, 0].sum(1) - X[:, 1].sum(1)
            mem = retain.sigmoid() * mem
            residual = prev * x
            if not linear:
                residual = residual - (mem * key).sum(1)
            mem = mem + (beta.sigmoid() / 3) * key * residual[:, None]
            key = torch.cat((signs[n, :, None], key[:, :2]), 1)
            prev = x
        loss = torch.stack(losses).mean()
        assert loss.isfinite()
        loss.backward()
        with torch.no_grad():
            g = theta.grad
            m1.mul_(0.9).add_(g, alpha=0.1)
            m2.mul_(0.999).addcmul_(g, g, value=0.001)
            theta.addcdiv_(
                m1 / (1 - 0.9**j), (m2 / (1 - 0.999**j)).sqrt() + 1e-8, value=-0.06
            )
            theta.grad = None
    return theta.detach().numpy().copy()


def exact(stream):
    s = t.start()
    signs = []
    out = []
    for n, (mat, pool, sign) in enumerate(stream):
        p = t.mode(s)[1]
        out.append((f.rank(probs(mat, p) @ pool), p))
        if n < len(stream) - 1:
            signs.append(sign)
            s = t.advance(s, mat.sum(1), n, signs)
    return out


def route(stream, quick, tau):
    # Lazy expansion. No 24-mass state is allocated until the first fallback.
    lo = hi = 0.5
    last = 0
    state = None
    log = []
    signs = []
    rows = []
    for n, ((mat, pool, sign), (probs0, _, _)) in enumerate(
        zip(stream, quick, strict=True)
    ):
        cert = certify(mat, pool, lo, hi)
        j = cert
        work = 0
        backup = j is None and f.gap(probs0) <= tau
        if backup:
            if state is None:
                state = t.start()
            work = n - last
            while last < n:
                state = t.advance(state, log[last], last, signs)
                last += 1
            j = f.rank(probs(mat, t.mode(state)[1]) @ pool)
        elif j is None:
            j = f.rank(probs0)
        rows.append(
            (
                j,
                cert,
                int(backup),
                work,
                last,
                None if state is None else state.tobytes(),
            )
        )
        signs.append(sign)
        log.append(mat.sum(1))
        lo, hi = bounds(lo, hi, log[-1])
    assert sum(row[3] for row in rows) == last
    return rows


def calibrate(traces, coef, rule):
    gaps = []
    for trace in traces:
        stream = encode(trace)
        ref = exact(stream)
        quick = model(stream, coef, rule)
        for (j, p), (prob, _, _), decision in zip(
            ref, quick, route(stream, quick, 0), strict=True
        ):
            if decision[1] is None and f.rank(prob) != j:
                gaps.append(f.gap(prob))
    return next(
        h for h in (0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0) if sum(x > h for x in gaps) <= 2
    )


def audit(stream, coef, tau, quick, rows):
    broken = []
    for change in (True, False, True, False):
        revised = [
            (m, p, s ^ int(change and i in (3, 9, 15)))
            for i, (m, p, s) in enumerate(stream)
        ]
        fast = model(revised, coef, "normal")
        oracle = route(revised, fast, tau)
        memo = [(p.tobytes(), w.tobytes(), mode) for p, w, mode in fast]
        if change:
            broken.append((memo, oracle))
        else:
            assert (
                memo == [(p.tobytes(), w.tobytes(), mode) for p, w, mode in quick]
                and oracle == rows
            )
    assert broken[0] == broken[1]
    return broken[0][1]


def run(stream, coef, tau, rule):
    fast = model(stream, coef, rule)
    return fast, route(stream, fast, tau)


def validate(seed, k, counts, net, tau, lin, alt):
    trace = f.collect(seed, 4, k, counts)
    stream = encode(trace)
    fast, sel = run(stream, net, tau, "normal")
    ref, external = run(stream, net, tau, "ref")
    linear, other = run(stream, lin, alt, "sum")
    for (p, s, _), (q, w, _) in zip(fast, ref, strict=True):
        np.testing.assert_allclose(p, q, rtol=0, atol=f.EPS)
        np.testing.assert_allclose(s, w, rtol=0, atol=f.EPS)
    fault = audit(stream, net, tau, fast, sel)
    eager = exact(stream)
    strict = route(stream, fast, 1.0)
    trial = {
        key: run(stream, net, tau, key)[1] for key in ("blind", "opposite", "late")
    }
    pending = []
    lo = hi = 0.5
    for n, (_, s, i, mat, out, pool, _, _) in enumerate(trace):
        j, p = eager[n]
        assert lo - 1e-12 <= p <= hi + 1e-12
        lo, hi = bounds(lo, hi, mat.sum(1))
        assert strict[n][0] == j
        assert sel[n][0] == external[n][0]
        scores = {
            "memory": sel[n][0],
            "direct": external[n][0],
            "analytic": j,
            "fast": f.rank(fast[n][0]),
            "linear": other[n][0],
            "static": f.rank(linear[n][0]),
            "now": f.rank(mat.ravel() @ pool),
        }
        scores.update({key: path[n][0] for key, path in trial.items()})
        ans = {key: out[index] for key, index in scores.items()}
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and fault[n][0] != sel[n][0]),
            "cert": int(sel[n][1] is not None),
            "backup": sel[n][2],
            "steps": sel[n][3],
            "lazy": strict[n][3],
            "linear": other[n][3],
            "passage": int(sel[n][3] > 1),
            "caught": max(0, sel[n][3] - 1),
            "mode": int(abs(fast[n][2] - 0.5) > 1e-10),
            "alloc": int(n == 0 and any(x[2] for x in sel)),
            "gate": round(100 * tau) if n == 0 else 0,
        }
        pending.append((s, ans, {key: i for key in ARMS}, diag))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    trainset = f.streams(seed, counts)
    fit, dev = trainset[:24], trainset[24:]
    y = f.labels(fit)
    net = train(fit, y)
    lin = train(fit, y, True)
    tau = calibrate(dev, net, "normal")
    alt = calibrate(dev, lin, "sum")
    return [validate(seed, k, counts, net, tau, lin, alt) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
