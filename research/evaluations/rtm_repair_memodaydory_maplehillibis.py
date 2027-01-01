"""Use a second observation only when the immediate likelihood is uninformative."""

import json

import rtm_repair_memodaydory_amberpondfinch as scaled
import rtm_repair_memodaydory_juniperbrooktern as base
import torch
from rtm_repair_memodaydory_ferncreekibis import act, coordinates
from rtm_repair_memodaydory_firhavenlark import N0, N1, arena, close, tick
from rtm_repair_memodaydory_willowfieldkite import choose, renew

SEEDS = range(424501001, 424501009)


def neutral(basis):
    return 0.9 * basis + 0.05 * (basis[:, :, N0, :] + basis[:, :, N1, :])


def branches(basis, r):
    m = neutral(basis)
    b = m.sum(2)
    coeff = r[:, 10:30].reshape(len(r), 2, 10)

    def option(sign):
        law = base.Policy.post(b, m, coeff, r.new_full((len(r), 1, 1), sign))
        return m + 0.1 * (law * b[:, :, None, :] - m)

    return torch.stack((m, option(0.0), option(1.0), option(-1.0)), 1)


def informative(scores):
    return scores.amax(1) - scores.amin(1) > 1.0e-12


def select_scores(now, later, ready):
    use = ready & (~informative(now)) & informative(later)
    return torch.where(use[:, None], later, now), use


def two_steps(policy, core, data, when, prefix, u, w, signal):
    # Two prior updates from D, with the actual instructions supplied to all readers.
    pred = prefix.clone()
    states = [(u.clone(), w.clone()) for _ in range(3)]
    for t in range(20):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        for j in (2, 1, 0):
            a, b = states[max(0, j - 1)]
            r = signal[ids, t] if j else torch.zeros_like(signal[ids, t])
            _, _, _, l, v, _ = base.transition(
                policy, core, *tick(data, ids, t), r, a[ids], b[ids]
            )
            states[j][0][ids], states[j][1][ids] = l, v
        if t + 1 < 20:
            left, right = states[2]
            _, mask, table, obs = tick(data, ids, t + 1)
            mass = left[ids].sum(1).unsqueeze(2) * right[ids] * obs
            pred[ids, t + 1] = arena.base.answers(
                mass / mass.flatten(1).sum(1)[:, None, None, None], mask, table
            )
    return pred


class Policy(base.Policy):
    name = "lagged"

    def schedule(self, core, data, when, u, w, r, size, kind="lagged"):
        n = len(u)
        schedule = base.broadcast(r, size)
        prob = r.new_full((n, 4), 0.25)
        applied = r.new_zeros(n, 4)
        info = {
            key: r.new_zeros(n, size, 4)
            for key in ("current", "delayed", "evidence", "belief")
        }
        info["use"] = r.new_zeros(n, size)
        left, right = u.clone(), w.clone()
        one = r.new_zeros(n, 4, 2, 10, 2)
        two = torch.zeros_like(one)
        for t in range(size):
            ids = (when < t).nonzero().flatten()
            if not len(ids):
                continue
            past = (when < t - 1).nonzero().flatten()
            if len(past):
                obs = data[3][past, t]
                now = (one[past] * obs[:, None]).sum((2, 3, 4))
                delay = (two[past] * obs[:, None]).sum((2, 3, 4))
                ready = (when[past] < t - 2) & (kind != "immediate")
                scores, use = select_scores(now, delay, ready)
                info["current"][past, t] = now
                info["delayed"][past, t] = delay
                info["evidence"][past, t] = scores
                info["use"][past, t] = use.to(r.dtype)
                prob[past] = renew(prob[past], scores, t - when[past] - 1)
                # Advance each previous candidate through this observation and D.
                l = left[past].repeat_interleave(4, 0)
                v = arena.norm(one[past].flatten(0, 1), 2)
                sign = tick(data, past, t)[0].repeat_interleave(4, 0)
                _, branch, _, observed = coordinates(
                    core, l, v, sign, obs.repeat_interleave(4, 0)
                )
                close(observed.reshape(-1, 4), now)
                two[past] = neutral(branch).reshape(-1, 4, 2, 10, 2)
            s, _, _, obs = tick(data, ids, t)
            a, b, _, actual = coordinates(core, left[ids], right[ids], s, obs)
            if len(past):
                close(actual[when[ids] < t - 1], (applied[past] * now).sum(1))
            choice = choose(prob[ids])
            schedule[ids, t, -2:] = act(choice)
            info["belief"][ids, t] = prob[ids]
            applied[ids] = (
                r.new_tensor([1.0, 0.0, 0.0, 0.0]) if kind == "shadow" else choice
            )
            one[ids] = branches(b, r[ids])
            next_mass = (applied[ids, :, None, None, None] * one[ids]).sum(1)
            left[ids] = a
            right[ids] = arena.norm(next_mass, 2)
        return schedule, info

    def controls(self, core, data, when, u, w, r, small, full, pred):
        for key, signal in (
            ("constant", base.broadcast(r, 20)),
            ("scaled", scaled.calibrated(r, 20)),
        ):
            scaled.add_control(key, signal, u, w, small, full, pred)
        for key in ("immediate", "shadow"):
            choice = self.schedule(core, data, when, u, w, r, 20, key)[0]
            scaled.add_control(key, choice, u, w, small, full, pred)
        trace = self.schedule(core, data, when, u, w, r, 20)[0]
        pred["recent"] = two_steps(self, core, data, when, pred["memory"], u, w, trace)
        expected = small(trace)
        for i, t in enumerate(when.tolist()):
            close(pred["recent"][i, : t + 4], expected[i, : t + 4])


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
