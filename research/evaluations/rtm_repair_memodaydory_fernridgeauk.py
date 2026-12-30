"""Isolate the effect of writing versus reading on the same frozen predictor."""

import json

import numpy as np
import rtm_repair_memodaydory_stoneislechat as b
import torch
from rtm_repair_memodaydory_stoneislechat import m, t, z

SEEDS = range(252501001, 252501005)
ARMS = (
    "memory",
    "direct",
    "read",
    "late",
    "frozen",
    "analytic",
    "opposite",
    "scrambled",
    "now",
)


def write(x, S, W, change, external):
    k, q, v, g = (x @ W).split((b.H, b.H, b.H, 2), dim=1)
    k = k / torch.sqrt(1 + k.square().sum(1, keepdim=True))
    q = q / torch.sqrt(1 + q.square().sum(1, keepdim=True))
    decay = (0.5 + 0.5 * g[:, 0].sigmoid())[:, None, None]
    gain = (g[:, 1, None] + change).sigmoid()
    old = S * decay
    if external:
        # Eight independent rank-one corrections, expressed using scalar column sums.
        prediction = (old * k[:, :, None]).sum(1)
        S = old + k[:, :, None] * (gain * (v - prediction))[:, None, :]
    else:
        error = v[:, None, :] - k[:, None, :] @ old
        S = old + k[:, :, None] @ (error * gain[:, None, :])
    return (q[:, None, :] @ S).squeeze(1), S


def forward(data, params, gate, site, external=False, record=False):
    x, w, base = data
    u, _, W, R = params
    delta = w @ gate
    current = x @ u
    S = torch.zeros((x.shape[1], b.H, b.H), dtype=x.dtype)
    T = torch.zeros_like(S)
    logits = []
    states = []
    for n, x0 in enumerate(current):
        val, S = write(x0, S, W[0], delta[n] if site == 0 else 0.0, external)
        if site == 1:
            val = val * (2 * delta[n].sigmoid())
        h, T, key = b.layer(torch.tanh(x0 + val), T, W[1], external)
        if site == 2:
            h = h * (2 * delta[n].sigmoid())
        logits.append(h @ R)
        if record:
            states.append((torch.stack((S, T)), key))
    scores = torch.stack(logits)
    weight = base * (scores - scores.amax(-1, keepdim=True)).exp()
    return weight / weight.sum(-1, keepdims=True), states


@torch.enable_grad()
def train_gate(data, y, model, site, steps=16):
    gate = torch.zeros((12, b.H), dtype=torch.float64, requires_grad=True)
    mean = torch.zeros_like(gate)
    variance = torch.zeros_like(gate)
    for n in range(1, steps + 1):
        p, _ = forward(data, model, gate, site)
        loss = -(p * y).sum(-1).log().mean()
        assert loss.isfinite().item()
        loss.backward()
        with torch.no_grad():
            grad = gate.grad + 0.0001 * gate
            mean.mul_(0.9).add_(grad, alpha=0.1)
            variance.mul_(0.999).addcmul_(grad, grad, value=0.001)
            gate.addcdiv_(
                mean / (1 - 0.9**n),
                (variance / (1 - 0.999**n)).sqrt() + 1e-8,
                value=-0.08,
            )
            gate.grad = None
    return gate.detach()


def fit(seed, counts, steps=16):
    x, y = b.training(seed, counts)
    assert y.shape == (24, 32, 8)
    front = tuple(z[:, :16] for z in x)
    front = front[0], torch.zeros_like(front[1]), front[2]
    back = tuple(z[:, 16:] for z in x)
    model = b.fit(front, y[:, :16], b.init(seed), 0, steps)
    gates = [train_gate(back, y[:, 16:], model, site, steps) for site in range(3)]
    return model, gates


def validate(seed, counts, params, gates):
    traces = [b.collect(seed, 4, k, counts) for k in range(8)]
    data = b.prepare(traces)
    g, read, late = gates
    p, states = forward(data, params, g, 0, record=True)
    ref, external = forward(data, params, g, 0, external=True, record=True)
    fixed, blank = b.forward(data, params, -1, record=True)
    np.testing.assert_allclose(ref.numpy(), p.numpy(), rtol=0, atol=1e-12)
    for (s, _), (q, _) in zip(states, external, strict=True):
        torch.testing.assert_close(s, q, rtol=0, atol=1e-12)
    alt = data[0], b.prepare(traces, "scrambled")[1], data[2]
    scores = {
        "memory": p,
        "direct": ref,
        "read": forward(data, params, read, 1)[0],
        "late": forward(data, params, late, 2)[0],
        "frozen": fixed,
        "analytic": data[-1],
        "opposite": forward(data, params, -g, 0)[0],
        "scrambled": forward(alt, params, g, 0)[0],
    }
    changes = []
    for mode in ("repair", "normal", "repair", "normal"):
        p1, s1 = forward(b.prepare(traces, mode), params, g, 0, record=True)
        changes.append((p1, s1))
        orig = p, states
        left = orig if mode == "normal" else changes[0]
        assert torch.equal(p1, left[0])
        for aa, bb in zip(s1, left[1], strict=True):
            assert torch.equal(aa[0], bb[0]) and torch.equal(aa[1], bb[1])
    results = []
    for k, trace in enumerate(traces):
        pending = []
        for n, (_, s, i, mat, out, pool, _, _) in enumerate(trace):
            answers = {
                name: z.choose(out, pool, q[n, k].numpy()) for name, q in scores.items()
            }
            answers["now"] = z.choose(out, pool, mat)
            assert answers["memory"] == answers["direct"]
            test = n in (6, 12, 18)
            changed = test and answers["memory"] != z.choose(
                out, pool, changes[0][0][n, k].numpy()
            )
            keys = (states[n][1][k] - blank[n][1][k]).abs().max().item()
            diag = {
                "revision": int(test),
                "restored": int(changed),
                "keys": int(keys > 1e-10),
            }
            pending.append((s, answers, {n: i for n in ARMS}, diag))
        results.append(t.v.finish(pending, ARMS, b.r.split(seed, 4, k)))
    return results


def batch(seed):
    counts = m.train(seed, z.Clock)
    return validate(seed, counts, *fit(seed, counts))


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": b.a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
