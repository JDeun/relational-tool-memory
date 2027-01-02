"""Use the next public observation to grade four trust choices at a common state."""

import json

import rtm_repair_memodaydory_frostashplover as base
import torch
from rtm_repair_memodaydory_firhavenlark import N0, N1, divide, reset
from rtm_repair_memodaydory_frostashplover import (
    arena,
    close,
    normalize,
    residual,
    tick,
)

SEEDS = range(420301001, 420301009)


def factor462(b, f, states):
    # Joint wire mass after the bit switch, before the common transport.
    mass = b[:, :, None, :] * states
    flip = mass * f[:, :, None, :]
    basis = mass - flip + flip.flip(-1)
    rho = 1.0 - f.sum(2)
    amplitude = torch.where(rho.abs() > 1e-10, rho.abs() * b.min(2).values, 0.0)
    return basis, amplitude


def candidates462(basis, amp, m, h):
    carried = basis.sum(2, keepdim=True)
    shared = carried * m[:, None, :, None]
    shift = amp[:, :, None] * h * m[:, None, :]
    contrast = torch.stack((shift, -shift), 3)
    near = 0.5 * (basis[:, :, N0, :] + basis[:, :, N1, :])
    return near, shared, contrast


def expert_weights462(basis, amp, m, h, obs):
    near, shared, contrast = candidates462(basis, amp, m, h)

    def value(a):
        return (a * obs).sum((1, 2, 3))

    stay = 0.9 * value(basis)
    raw = stay + 0.1 * value(near)
    common = stay + 0.1 * value(shared)
    bonus = 0.1 * value(contrast)
    return torch.stack((raw, common, common + bonus, common - bonus), 1)


def active462(basis, amp, m, h, pi):
    p = pi[:, 0, None, None, None]
    d = (pi[:, 2] - pi[:, 3])[:, None, None, None]
    near, shared, contrast = candidates462(basis, amp, m, h)
    return 0.9 * basis + 0.1 * (p * near + (1.0 - p) * shared + d * contrast)


def coordinates(core, l, v, s, obs):
    post, q, z = arena.state.compact_step(l, v, obs)
    now = post.sum((2, 3))
    old = l.sum((2, 3))
    features = torch.stack(
        [torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)],
        1,
    )
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    rho = fade * (features @ l.new_tensor(core[3:])).sigmoid()
    after = reset(post, rho)
    f = arena.base.switches(l, scale, lag, s)
    b = after.sum(1)
    rates = divide((after * f[..., None]).sum(1), b)
    edge = f[..., None]
    left = after * (1 - edge) + (after * edge).flip(-1)
    basis, amp = factor462(b, rates, q)
    close(basis.sum(2), left.sum(1))
    return left, basis, amp, z


def act(weights):
    strength = weights[:, 1:].sum(1).clamp(0.0, 1.0)
    alpha = divide(weights[:, 2] - weights[:, 3], strength).clamp(-1.0, 1.0)
    return torch.stack((alpha, 4 * strength), 1)


class Policy(base.Policy):
    name = "evidence"

    def choose(self, weights):
        return weights

    def schedule(self, core, data, when, u, w, r, size, shadow=False):
        n = len(u)
        schedule = base.broadcast(r, size)
        prob = r.new_full((n, 4), 0.25)
        applied = prob.clone()
        evidence = r.new_zeros(n, size, 4)
        belief = torch.zeros_like(evidence)
        left, right = u.clone(), w.clone()
        m = r[:, :10]
        h = residual.median461(m, r[:, 10:30].reshape(n, 2, 10))
        basis = torch.zeros_like(w)
        amp = r.new_zeros(n, 2)
        off = r.new_tensor([1.0, 0.0, 0.0, 0.0])
        for t in range(size):
            ids = (when < t).nonzero().flatten()
            if not len(ids):
                continue
            # Score yesterday's alternatives before selecting today's write.
            past = (when < t - 1).nonzero().flatten()
            if len(past):
                obs = data[3][past, t]
                scores = expert_weights462(
                    basis[past], amp[past], m[past], h[past], obs
                )
                assert scores.min() >= -1.0e-12
                evidence[past, t] = scores
                prob[past] = normalize(prob[past] * scores.clamp_min(0.0))
            s, _, _, obs = tick(data, ids, t)
            a, b, c, z = coordinates(core, left[ids], right[ids], s, obs)
            if len(past):
                close(z[when[ids] < t - 1], (applied[past] * scores).sum(1))
            policy = self.choose(prob[ids])
            schedule[ids, t, -2:] = act(policy)
            belief[ids, t] = prob[ids]
            applied[ids] = off if shadow else policy
            basis[ids], amp[ids] = b, c
            joint = active462(b, c, m[ids], h[ids], applied[ids])
            left[ids] = a
            right[ids] = arena.norm(joint, 2)
        return schedule, {"evidence": evidence, "belief": belief}

    def controls(self, core, data, when, u, w, r, small, full, pred):
        high = base.broadcast(r, 20)
        steady = base.directed(high, 0.0)
        steady[:, :, -1] = 3.0
        shadow = self.schedule(core, data, when, u, w, r, 20, shadow=True)[0]
        table = u.unsqueeze(3) * w.unsqueeze(1)
        for k, signal in {"high": high, "static": steady, "shadow": shadow}.items():
            pred[k] = small(signal)
            pred["single_" + k] = full(table, signal, single=True)
        pred["high_common"] = small(base.directed(high, 0.0))


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
