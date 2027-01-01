"""Abstain on opposite lag evidence, keeping the posterior for the next decision."""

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
    lag_update465,
    pack_advance465,
    packed_score465,
    scaled,
    tick,
)

SEEDS = range(426301001, 426301009)


def release_schedule465(
    core, data, when, u, w, r, size, mode="hold", shadow=False, packed=True
):
    n = len(r)
    path = base.broadcast(r, size)
    pi = r.new_full((n, 4), 0.25)
    applied = r.new_zeros(n, 4)
    done = torch.zeros(n, dtype=torch.bool)
    info = {
        key: r.new_zeros(n, size, 4)
        for key in ("current", "delayed", "evidence", "belief", "proposed")
    }
    info["conflict"] = r.new_zeros(n, size)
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
            scores, new, choice, winner, clash = lag_update465(
                pi[past], now, later, t - when[past] - 1, mode
            )
            pi[past] = new
            release = clash & (choice[:, 0] == 0.0) & ~done[past]
            engage[subset] = torch.where(release[:, None], choice, winner)
            done[past] |= release
            info["current"][past, t] = now
            info["delayed"][past, t] = later
            info["evidence"][past, t] = scores
            info["conflict"][past, t] = clash.to(r.dtype)
            info["proposed"][past, t] = choice
        info["belief"][ids, t] = pi[ids]
        path[ids, t, -2:] = act(engage)
        applied[ids] = r.new_tensor([1.0, 0.0, 0.0, 0.0]) if shadow else engage
        basis[ids] = b
        candidates = branches(b, r[ids])
        actual_next = (applied[ids, :, None, None, None] * candidates).sum(1)
        left[ids] = a
        right[ids] = arena.norm(actual_next, 2)
    return path, info


def split_actions465(held, info, when):
    allowed = (info["conflict"] > 0) & (info["proposed"][:, :, 0] == 0.0)
    first = allowed & (allowed.long().cumsum(1) == 1)
    later = (first.long().cumsum(1) > 0) & ~first
    assert not (first & (torch.arange(held.shape[1])[None, :] <= when[:, None])).any()
    fixed = held.clone()
    fixed[:, :, -2:][first] = act(info["proposed"][first])
    mask = held.new_zeros(held.shape)
    off = torch.where(later[:, :, None], mask, held)
    on = torch.where(later[:, :, None], mask, fixed)
    return first, fixed, off, on


class Policy(mix.Policy):
    name = "hold_lags"
    mode = "hold"

    def controls(self, core, data, when, u, w, r, small, full, pred):
        super().controls(core, data, when, u, w, r, small, full, pred)
        args = core, data, when, u, w, r, 20
        trace, info = self.schedule(*args)
        mean = mix.schedule465(*args)[0]
        scaled.add_control("mean_lag", mean, u, w, small, full, pred)
        first, fixed, off, on = split_actions465(trace, info, when)
        free = release_schedule465(*args)[0]
        pred["release_fixed"] = small(fixed)
        pred["release_auto"] = small(free)
        pred["tail_hold"] = small(off)
        pred["tail_release"] = small(on)
        held = small(trace)
        for i, at in enumerate(first):
            t = int(at.long().argmax()) if at.any() else 19
            assert torch.equal(free[i, : t + 1], fixed[i, : t + 1])
            assert torch.equal(trace[i, :t], mean[i, :t])
            close(held[i, : t + 1], pred["release_fixed"][i, : t + 1])
            close(held[i, : t + 2], pred["tail_hold"][i, : t + 2])
            for key in ("release_auto", "tail_release", "mean_lag"):
                close(pred[key][i, : t + 2], pred["release_fixed"][i, : t + 2])


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
