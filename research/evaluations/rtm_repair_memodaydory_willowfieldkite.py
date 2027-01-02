"""Let new likelihoods switch conditional memory off and back on."""

import json

import rtm_repair_memodaydory_ferncreekibis as soft
import rtm_repair_memodaydory_frostashplover as base
import torch
from rtm_repair_memodaydory_ferncreekibis import (
    act,
    active462,
    coordinates,
    expert_weights462,
)
from rtm_repair_memodaydory_frostashplover import (
    arena,
    close,
    normalize,
    residual,
    tick,
)

SEEDS = range(420501001, 420501009)


def choose(weights):
    # No information -> ignore. A tie between opposite signs -> common.
    eligible = weights >= weights.amax(1, keepdim=True) - 1.0e-12
    selected = eligible.to(torch.int64).argmax(1)
    tie = (selected == 2) & eligible[:, 3]
    return torch.eye(4, dtype=weights.dtype, device=weights.device)[
        torch.where(tie, 1, selected)
    ]


def renew(prob, z, age):
    # The n-th likelihood sees a 1/n share of a fresh uniform prior.
    age = age.to(prob.dtype)[:, None]
    assert age.min() >= 1
    return normalize(((age - 1) * prob + 0.25) * z.clamp_min(0.0))


class Hard(soft.Policy):
    def choose(self, weights):
        return choose(weights)


class Policy(Hard):
    name = "renewed"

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
                prob[past] = renew(prob[past], scores, t - when[past] - 1)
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
        super().controls(core, data, when, u, w, r, small, full, pred)
        table = u.unsqueeze(3) * w.unsqueeze(1)
        for key, rule in [("cumulative", Hard()), ("soft", soft.Policy())]:
            signal = rule.schedule(core, data, when, u, w, r, 20)[0]
            pred[key] = small(signal)
            pred["single_" + key] = full(table, signal, single=True)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
