"""Mix two predictive lags before updating the action weights."""

import json

import rtm_repair_memodaydory_amberpondfinch as scaled
import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_maplehillibis as previous
import torch
from rtm_repair_memodaydory_ferncreekibis import act, coordinates
from rtm_repair_memodaydory_firhavenlark import N0, N1, arena, close, divide, tick
from rtm_repair_memodaydory_maplehillibis import branches
from rtm_repair_memodaydory_willowfieldkite import choose, renew


def delayed465(core, l, candidates, signs, obs):
    # l is [B,C,S,I], candidates is [B,A,S,W,I]. The four alternatives
    # have the same state/bit totals and the same cause conditionals.
    mass = l.sum(1)
    cond = divide(l, mass[:, None])
    z1 = candidates * obs[:, None]
    z = z1.sum((2, 3, 4))
    assert z.amin() > 0
    t = z1 / z[:, :, None, None, None]
    b = t.sum(3)
    old = l.sum((2, 3))
    now = torch.einsum("basi,bcsi->bac", b, cond)
    features = torch.stack(
        (
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(2),
            (now - old[:, None]).abs().sum(2),
        ),
        2,
    )
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    rho = fade * (features * l.new_tensor(core[3:])).sum(2).sigmoid()
    f = arena.base.switches(l, scale, lag, signs)
    avg = (cond * f[:, :, :, None]).sum(1)
    pi = l.new_tensor(arena.base.MASS)
    mix = (pi[None, :, None] * f).sum(1)
    mean = avg[:, None] + rho[:, :, None, None] * (mix[:, None, :, None] - avg[:, None])
    flip = t * mean.unsqueeze(3)
    y = t - flip + flip.flip(-1)
    next_mass = 0.9 * y + 0.05 * (y[:, :, :, N0, :] + y[:, :, :, N1, :])
    return next_mass, z


def pack_advance465(core, l, basis, signs, obs, r):
    options = branches(basis, r)
    # Store the two per-bit switch rates for each hypothesis, not its next joint.
    f = arena.base.switches(l, *(l.new_tensor(core[:2]).sigmoid() * 0.8), signs)
    mix = (l.new_tensor(arena.base.MASS)[None, :, None] * f).sum(1)
    cond = divide(l, l.sum(1, keepdim=True))
    avg = (cond * f[:, :, :, None]).sum(1)
    raw = options * obs[:, None]
    z = raw.sum((2, 3, 4))
    assert z.amin() > 0
    post = raw.sum(3) / z[:, :, None, None]
    cause = torch.einsum("basi,bcsi->bac", post, cond)
    feat = torch.stack(
        (
            torch.ones_like(z),
            2 * z - 1,
            cause.square().sum(2),
            (cause - l.sum((2, 3))[:, None]).abs().sum(2),
        ),
        2,
    )
    decay = (
        0.5
        * l.new_tensor(core[2]).sigmoid()
        * (feat * l.new_tensor(core[3:])).sum(2).sigmoid()
    )
    mean = avg[:, None] + decay[:, :, None, None] * (
        mix[:, None, :, None] - avg[:, None]
    )
    return mean, z


def packed_score465(basis, r, previous_obs, mean, current_obs):
    # Reconstruct four alternatives from a single pre-transport state.
    raw = branches(basis, r) * previous_obs[:, None]
    z = raw.sum((2, 3, 4))
    y = 0.9 * current_obs + 0.05 * (current_obs[:, :, N0, :] + current_obs[:, :, N1, :])
    edge = mean.unsqueeze(3)
    known = y[:, None]
    cost = known + edge * (known.flip(-1) - known)
    return (raw * cost).sum((2, 3, 4)) / z


def lag_update465(prob, now, delayed, age, mode):
    valid = (age >= 2)[:, None]
    # Choose the mixture weights before considering this observation.
    if mode == "short":
        score = now
    elif mode == "long":
        score = torch.where(valid, delayed, now)
    else:
        score = torch.where(valid, (now + delayed) * 0.5, now)
    pi = renew(prob, score, age)
    first = now[:, 2] - now[:, 3]
    prior = delayed[:, 2] - delayed[:, 3]
    conflict = (
        (age >= 2)
        & (first.abs() > 1.0e-12)
        & (prior.abs() > 1.0e-12)
        & (first * prior < 0.0)
    )
    proposed = choose(pi)
    if mode == "hold":
        engage = torch.where(
            conflict[:, None], prob.new_tensor([1.0, 0.0, 0.0, 0.0]), proposed
        )
    else:
        engage = proposed
    return score, pi, proposed, engage, conflict


def schedule465(
    core, data, when, u, w, r, size, mode="mean", shadow=False, packed=True
):
    n = len(r)
    path = base.broadcast(r, size)
    pi = r.new_full((n, 4), 0.25)
    applied = r.new_zeros(n, 4)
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
            engage[subset] = winner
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


class Policy(base.Policy):
    name = "both_lags"
    mode = "mean"

    def schedule(self, core, data, when, u, w, r, size):
        return schedule465(core, data, when, u, w, r, size, self.mode)

    def controls(self, core, data, when, u, w, r, small, full, pred):
        args = core, data, when, u, w, r, 20
        old = previous.Policy().schedule(*args)[0]
        for key, signal in (
            ("constant", base.broadcast(r, 20)),
            ("scaled", scaled.calibrated(r, 20)),
            ("priority", old),
        ):
            scaled.add_control(key, signal, u, w, small, full, pred)
        for key, mode, shadow in (
            ("immediate", "short", False),
            ("older", "long", False),
            ("shadow", self.mode, True),
        ):
            signal = schedule465(*args, mode, shadow)[0]
            scaled.add_control(key, signal, u, w, small, full, pred)
        trace, proof = self.schedule(*args)
        full_trace, full_proof = schedule465(*args, self.mode, False, False)
        close(trace, full_trace)
        for key in proof:
            close(proof[key], full_proof[key])
        pred["recent"] = previous.two_steps(
            self, core, data, when, pred["memory"], u, w, trace
        )
        expected = small(trace)
        for i, t in enumerate(when.tolist()):
            close(pred["recent"][i, : t + 4], expected[i, : t + 4])


SEEDS = range(426101001, 426101009)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
