"""Choose a verified association, its reversal, a common target or no write."""

import json

import rtm_repair_memodaydory_greenmistauk as ranked
import rtm_repair_memodaydory_saffronlakewren as base
import torch
from rtm_repair_memodaydory_ferncreekibis import (
    act,
    active462,
    coordinates,
    expert_weights462,
)
from rtm_repair_memodaydory_frostashplover import arena, close, residual, tick
from rtm_repair_memodaydory_willowfieldkite import choose, renew

SEEDS = range(422501001, 422501009)


class Policy(base.Policy):
    name = "renewed"
    choose = staticmethod(choose)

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
            a, b, _, z = coordinates(core, left[ids], right[ids], s, obs)
            c = b.sum(2).min(2).values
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
        prefix = pred["memory"]
        for rule, key in [(base.Policy(), "median"), (ranked.Policy(), "quantile")]:
            ranked.fixed_controls(rule, key, data, core, when, u, w, r, pred)
        table = u.unsqueeze(3) * w.unsqueeze(1)
        for key, signal in [
            ("shadow", self.schedule(core, data, when, u, w, r, 20, True)[0]),
            ("transfer", base.hard.Policy().schedule(core, data, when, u, w, r, 20)[0]),
        ]:
            pred[key] = small(signal)
            pred["single_" + key] = full(table, signal, single=True)
        timeline = self.schedule(core, data, when, u, w, r, 20)[0]
        pred["before_same"] = base.before.propagated(
            base.before.Policy(), core, data, when, prefix, u, w, timeline
        )[0]
        pred["single_before_same"] = base.before.dense_path(
            base.before.Policy(), core, data, when, prefix, table, timeline, single=True
        )


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
