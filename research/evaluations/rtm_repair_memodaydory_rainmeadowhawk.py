"""Learn how each action predicts observations at two lags."""

import json

import rtm_repair_memodaydory_oakhollowtern as mix
import torch
from rtm_repair_memodaydory_oakhollowtern import (
    act,
    arena,
    base,
    branches,
    choose,
    close,
    coordinates,
    delayed465,
    pack_advance465,
    packed_score465,
    scaled,
    tick,
)

SEEDS = range(426501001, 426501009)


def joint_update465(joint, now, later, age, mode):
    if mode == "product":
        joint = joint.sum(2, keepdim=True) * joint.sum(1, keepdim=True)
    elif mode == "reset":
        joint = joint.sum(1, keepdim=True).expand_as(joint) * 0.5
    else:
        assert mode == "joint"
    prior = joint + (0.125 - joint) / age[:, None, None]
    delayed = torch.where((age > 1)[:, None], later, now)
    likelihood = torch.stack((now, delayed), dim=1)
    mass = prior * likelihood
    score = mass.sum(1) / prior.sum(1)
    posterior = mass / mass.sum((1, 2), keepdim=True)
    return score, posterior


def joint_schedule465(
    core, data, when, u, w, r, size, mode="joint", shadow=False, packed=True
):
    n = len(r)
    path = base.broadcast(r, size)
    pi = r.new_full((n, 4), 0.25)
    joint = r.new_full((n, 2, 4), 0.125)
    applied = r.new_zeros(n, 4)
    info = {
        key: r.new_zeros(n, size, 4)
        for key in ("current", "delayed", "evidence", "belief", "proposed")
    }
    info["conflict"] = r.new_zeros(n, size)
    info["joint"] = r.new_zeros(n, size, 2, 4)
    left, right = u.clone(), w.clone()
    basis = torch.zeros_like(w)
    if packed:
        previous = torch.zeros_like(w)
        prior_obs = torch.zeros_like(w)
        rates = r.new_zeros(n, 4, 2, 2)
    else:
        two = r.new_zeros(n, 4, 2, 10, 2)
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        past = (when < t - 1).nonzero().flatten()
        sign, _, _, obs = tick(data, ids, t)
        a, b, _, actual = coordinates(core, left[ids], right[ids], sign, obs)
        engage = choose(pi[ids])
        info["proposed"][ids, t] = engage
        if len(past):
            subset = when[ids] < t - 1
            x, sub = obs[subset], sign[subset]
            if packed:
                later = r.new_zeros(len(past), 4)
                ready = when[past] < t - 2
                p = past[ready]
                if len(p):
                    later[ready] = packed_score465(
                        previous[p], r[p], prior_obs[p], rates[p], x[ready]
                    )
                rates[past], now = pack_advance465(
                    core, left[past], basis[past], sub, x, r[past]
                )
                previous[past] = basis[past]
                prior_obs[past] = x
            else:
                later = (two[past] * x[:, None]).sum((2, 3, 4))
                one = branches(basis[past], r[past])
                two[past], now = delayed465(core, left[past], one, sub, x)
            close(actual[subset], (applied[past] * now).sum(1))
            age = t - when[past] - 1
            scores, post = joint_update465(joint[past], now, later, age, mode)
            joint[past] = post
            new = post.sum(1)
            choice = winner = choose(new)
            first = now[:, 2] - now[:, 3]
            second = later[:, 2] - later[:, 3]
            clash = (
                (age >= 2)
                & (first.abs() > 1.0e-12)
                & (second.abs() > 1.0e-12)
                & (first * second < 0.0)
            )
            pi[past] = new
            engage[subset] = winner
            info["current"][past, t] = now
            info["delayed"][past, t] = later
            info["evidence"][past, t] = scores
            info["conflict"][past, t] = clash.to(r.dtype)
            info["proposed"][past, t] = choice
        info["belief"][ids, t] = pi[ids]
        info["joint"][ids, t] = joint[ids]
        path[ids, t, -2:] = act(engage)
        applied[ids] = r.new_tensor([1.0, 0.0, 0.0, 0.0]) if shadow else engage
        basis[ids] = b
        candidates = branches(b, r[ids])
        actual_next = (applied[ids, :, None, None, None] * candidates).sum(1)
        left[ids] = a
        right[ids] = arena.norm(actual_next, 2)
    return path, info


class Policy(mix.Policy):
    name = "joint_lags"
    mode = "joint"

    def schedule(self, core, data, when, u, w, r, size):
        return joint_schedule465(core, data, when, u, w, r, size, self.mode)

    def controls(self, core, data, when, u, w, r, small, full, pred):
        args = core, data, when, u, w, r, 20
        old = mix.previous.Policy().schedule(*args)[0]
        for key, signal in (
            ("constant", base.broadcast(r, 20)),
            ("scaled", scaled.calibrated(r, 20)),
            ("priority", old),
        ):
            scaled.add_control(key, signal, u, w, small, full, pred)
        for key, mode in (
            ("immediate", "short"),
            ("older", "long"),
            ("mean_lag", "mean"),
            ("hold_lag", "hold"),
        ):
            signal, signals = mix.schedule465(*args, mode)
            if mode == "mean":
                reset, reset_proof = joint_schedule465(*args, "reset")
                close(signal, reset)
                for k in signals:
                    close(signals[k], reset_proof[k])
            scaled.add_control(key, signal, u, w, small, full, pred)
        for key, mode, shadow in (
            ("shadow", self.mode, True),
            ("independent_lag", "product", False),
        ):
            signal = joint_schedule465(*args, mode, shadow)[0]
            scaled.add_control(key, signal, u, w, small, full, pred)
        trace, proof = self.schedule(*args)
        full_trace, full_proof = joint_schedule465(*args, self.mode, False, False)
        close(trace, full_trace)
        for key in proof:
            close(proof[key], full_proof[key])
        pred["recent"] = mix.previous.two_steps(
            self, core, data, when, pred["memory"], u, w, trace
        )
        expected = small(trace)
        for i, t in enumerate(when.tolist()):
            close(pred["recent"][i, : t + 4], expected[i, : t + 4])


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
