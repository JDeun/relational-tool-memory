"""Update the trust used for the next transition with predictive evidence."""

import json

import rtm_repair_memodaydory_brookcliffkite as b
import rtm_repair_memodaydory_meadowashlark as a
import rtm_repair_memodaydory_prairiewindauk as c
import torch
from rtm_repair_memodaydory_meadowashlark import (
    arena,
    close,
    fingerprint,
    phase,
    prior469,
    tick,
)

SEEDS = range(440101001, 440101009)


def first_gate(x, role):
    if role == "always":
        return torch.ones_like(x)
    if role == "ignore":
        return torch.zeros_like(x)
    return torch.full_like(x, 0.5)


def forecast472(state, edge, r, pi, role):
    H = edge[:, :, :, None, None]
    q = r[:, None, None, None, None]
    if role == "mean":
        H = (H * pi).sum(1, keepdim=True)
    if role == "inverse":
        H = 0.84 - H
    if role == "null":
        H = q
    plus = state + H * (state.flip(-1) - state)
    base = state if role == "carry" else state.sum(1, keepdim=True)
    minus = base + q * (base.flip(-1) - base)
    return plus, minus if role == "carry" else minus * pi


def posterior472(plus, minus, g, obs, dense):
    # g belongs to the previous transition. Marginalize signs only after
    # measuring whether the two signed innovations cancel.
    a1 = g[:, None, :, None, None]
    if dense:
        f, r = plus * obs[:, None], minus * obs[:, None]
        full = (a1 * f) + (1 - a1) * r
        high = f.sum((1, 3, 4))
        low = r.sum((1, 3, 4))
        diff = high - low
        z = full.sum((1, 3, 4))
    else:
        full = (minus + a1 * (plus - minus)) * obs[:, None]
        z = full.sum((1, 3, 4))
        diff = (
            ((plus[..., 0] - minus[..., 0]).sum(1)) * (obs[..., 0] - obs[..., 1])
        ).sum(-1)
        high = z + (1 - g) * diff
        low = z - g * diff
    scale = z.sum(1)
    assert scale.min() > 0 and high.min() > -1.0e-10 and low.min() > -1.0e-10
    return full / scale[:, None, None, None, None], high, low, z


def adapt472(g, f, r, z, role):
    if role in {"fixed", "always", "ignore"}:
        return first_gate(g, role)
    raw = (g * f).sum(-1) / z.sum(-1)
    if role == "reverse":
        raw = 1 - raw
    return (0.05 + 0.90 * raw)[:, None].expand_as(g)


def path472(
    data, core, coef, init, when, role="update", dense=False, size=20, adapt=adapt472
):
    mass, live = b.initial471(init, dense)
    n = len(mass)
    trace = mass.new_zeros(n, size, 4)
    ref = mass.new_zeros(n, 2, 28, 2)
    pi = mass.new_tensor(arena.base.MASS)[None, :, None, None, None]
    state = mass.new_zeros(n, 9, 2, 28, 2)
    edge = mass.new_zeros(n, 9, 2)
    rate = mass.new_zeros(n)
    gate = first_gate(mass.new_zeros(n, 2), role)
    if dense:
        forwards = torch.zeros_like(state)
        returns = torch.zeros_like(state)
    tags = []
    diary = mass.new_zeros(n, size, 8)
    for t in range(size):
        join = b.opening471(data, t, core, coef, when, (mass, live), trace, dense)
        if join is not None:
            ids, _, on, w, weights, _ = join
            ref[ids] = w
            joint = (on * weights[:, :, None, None, None, None]).sum(1)
            close(joint.sum(1), w)
            if dense:
                forwards[ids] = returns[ids] = joint
            state[ids] = joint

        rows = (when < t).nonzero().flatten()
        if len(rows):
            sign, mask, tab, public = tick(data, rows, t)
            obs = public[:, :, phase.LABEL, :]
            ref[rows], (u, v, r, rho) = b.shared471(ref[rows], obs, sign, core, coef)
            if dense:
                plus, minus = forwards[rows], returns[rows]
            else:
                plus, minus = forecast472(state[rows], edge[rows], rate[rows], pi, role)
                first = when[rows] + 1 == t
                # No forecast is due on the first read, including inverse-rate controls.
                plus[first] = minus[first] = state[rows[first]]
            g = gate[rows]
            post, h, l, z = posterior472(plus, minus, g, obs, dense)
            next_gate = adapt(g, h, l, z, role)
            # No gate update before two competing forecasts have been made.
            gate[rows] = torch.where((when[rows] + 1 == t)[:, None], g, next_gate)
            diary[rows, t] = torch.cat([g, h, l, z], 1)
            if dense:
                trace[rows, t] = b.read466(b.read_phase469(post.sum(1)), mask, tab)
            else:
                cols = b.columns471(mask, tab)
                trace[rows, t] = (post.sum(1).flatten(1)[:, None] @ cols).squeeze(1)
            back = rho[:, None, None, None, None]
            if dense:
                mixed = (1 - back) * post + back * pi * post.sum(1, keepdim=True)
                pre = b.advance_phase469(mixed, u, v)
                H = b.edges466(pre, core, sign)[:, :, :, None, None]
                forwards[rows] = (1 - H) * pre + H * pre.flip(-1)
                avg = pre.sum(1, keepdim=True)
                q = r[:, None, None, None, None]
                returns[rows] = pi * ((1 - q) * avg + q * avg.flip(-1))
                state[rows] = pre
            else:
                pre = b.advance_phase469(post, u, v)
                state[rows] = pre + back * (pi * pre.sum(1, keepdim=True) - pre)
                edge[rows] = b.edges466(pre, core, sign)
                rate[rows] = r
        tags.append(fingerprint(*live, mass, ref, state, gate, edge, rate, trace[:, t]))
    return trace, tags, state, ref, diary, gate


MODES = ("fixed", "reverse", "always", "ignore", "mean", "null", "inverse", "carry")


def research472(data, core, public, calls, coef, pred, errors):
    info, prior_repair = c.research_c471(data, core, public, calls, coef, pred, errors)
    pred["cells_c471"] = pred.pop("switch")
    pred["check_c471"] = pred.pop("switch_check")
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))

    def build(records, controls):
        init = prior469(records, coef)

        def run(**kw):
            return path472(data, core, coef, init, when, **kw)

        path, tags, buf, ref, log, gates = run()
        direct = run(dense=True)
        errors.extend(
            close(x, y)
            for x, y in zip(
                (path, buf, ref, log, gates), (direct[0], *direct[2:]), strict=True
            )
        )
        if controls:
            info.update(
                method="predictive",
                live_tags=tags,
                live=log.tolist(),
                live_last=gates.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            for key in MODES:
                pred[key + "472"] = run(role=key)[0]
            mix = log[:, :, :1]
            pred["output472"] = mix * pred["always472"] + (1 - mix) * pred["ignore472"]
            errors.append(close(pred["null472"], pred["ignore472"]))
            for i, t in enumerate(when.tolist()):
                for key in MODES:
                    end = t + (3 if key in ("fixed", "reverse") else 2)
                    close(path[i, :end], pred[key + "472"][i, :end])
            for size in range(1, 21):
                short = path472(
                    a.prefix471(data, index, size), core, coef, init, when, size=size
                )
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[4], log[:, :size])
                )
        return path, tags, log, gates

    path, tags, log, gates = build(public, True)

    def repair(records):
        a.rank(prior_repair(records))
        clean = [a.flip(v[0], v[1]) for v in records]
        fixed, restored, values, final = build(clean, False)
        for src, original, expected, notes, last in (
            (public, path, tags, log, gates),
            (clean, fixed, restored, values, final),
        ):
            replay, got, entries, end = build(src, False)
            assert (
                got == expected
                and torch.equal(replay, original)
                and torch.equal(entries, notes)
                and torch.equal(end, last)
            )
        info["live_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return a.study(seeds, experiment=research472)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
