"""Reallocate only within each observed-state marginal after verification."""

import json

import rtm_repair_memodaydory_brookcliffkite as b
import rtm_repair_memodaydory_meadowashlark as a
import torch
from rtm_repair_memodaydory_meadowashlark import (
    arena,
    close,
    fingerprint,
    phase,
    prior469,
    tick,
)

SEEDS = range(438501001, 438501009)


def cause_join471(m, route, dense):
    # m is the mixture just after updating and moving each origin once.
    assert m.min() >= -1.0e-12
    pi = m.new_tensor(arena.base.MASS)[None, :, None, None, None]
    x = m.sum(1, keepdim=True)
    if dense:
        conditional = torch.where(x > 0, m / x, pi)
        s = conditional / (conditional + pi)
        delta = 0.45 * (s - (s * conditional).sum(1, keepdim=True))
    else:
        ideal = x * pi
        s = torch.where(m + ideal > 0, m / (m + ideal), 0.5)
        mean = torch.where(x > 0, (m * s).sum(1, keepdim=True) / x, 0.5)
        delta = 0.45 * (s - mean)
    assert delta.abs().max() <= 0.45 + 1.0e-10
    if route == "reverse":
        delta = -delta
    elif route == "flat":
        delta = torch.zeros_like(delta)
    elif route == "all":
        delta = torch.full_like(delta, 0.5)
    elif route == "none":
        delta = torch.full_like(delta, -0.5)
    else:
        assert route == "local"
    on = m * (0.5 + delta)
    off = (m - on).sum(1, keepdim=True)
    if route not in ("all", "none"):
        close(off, 0.5 * x)
    return torch.cat((off, on), 1)


def cells471(
    data, core, coef, init, when, route="local", kind="f", dense=False, size=20
):
    mass, live = b.initial471(init, dense)
    n = len(mass)
    trace = mass.new_zeros(n, size, 4)
    ref = mass.new_zeros(n, 2, 28, 2)
    pi = mass.new_tensor(arena.base.MASS)[None, :, None, None, None]
    state = (
        mass.new_zeros(n, 2, 9, 2, 28, 2) if dense else mass.new_zeros(n, 10, 2, 28, 2)
    )
    tags = []
    for t in range(size):
        join = b.opening471(data, t, core, coef, when, (mass, live), trace, dense)
        if join is not None:
            ids, _, on, w, weights, _ = join
            ref[ids] = w
            m = (on * weights[:, :, None, None, None, None]).sum(1)
            close(m.sum(1), w)
            pair = cause_join471(m, route, dense)
            state[ids] = (
                torch.stack((pi * pair[:, :1], pair[:, 1:]), 1) if dense else pair
            )
        rows = (when < t).nonzero().flatten()
        if len(rows):
            sign, mask, tab, public = tick(data, rows, t)
            obs = public[:, :, phase.LABEL, :]
            ref[rows], rates = b.shared471(ref[rows], obs, sign, core, coef)
            if dense:
                assert kind == "f"
                state[rows], trace[rows, t] = b.external471(
                    state[rows], obs, mask, tab, sign, core, rates
                )
            else:
                updated, ans, z = b.tail471(
                    state[rows],
                    obs,
                    b.columns471(mask, tab),
                    sign,
                    core,
                    coef,
                    rates,
                    kind,
                )
                state[rows] = updated / z[:, None, None, None, None]
                trace[rows, t] = ans / z[:, None]
        tags.append(fingerprint(*live, mass, ref, state, trace[:, t]))
    return trace, tags, state, ref


MODES = {
    "reverse_cell471": ("reverse", "f"),
    "all_cell471": ("all", "f"),
    "none_cell471": ("none", "f"),
    "null_cell471": ("local", "r"),
    "mean_cell471": ("local", "mean"),
    "invert_cell471": ("local", "inverse"),
}


def research_c471(data, core, public, calls, coef, pred, errors):
    info, prior_repair = b.research_b471(data, core, public, calls, coef, pred, errors)
    info["method"] = "cells"
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    pred["common_b471"] = pred.pop("switch")
    pred["check_b471"] = pred.pop("switch_check")

    def build(records, controls):
        init = prior469(records, coef)

        def run(**kw):
            return cells471(data, core, coef, init, when, **kw)

        path, tags, buf, ref = run()
        direct = run(dense=True)
        errors.extend(
            [
                close(path, direct[0]),
                close(buf[:, 0], direct[2][:, 0].sum(1)),
                close(buf[:, 1:], direct[2][:, 1]),
                close(ref, direct[3]),
            ]
        )
        if controls:
            info.update(cell_tags=tags)
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            for k, (route, kind) in MODES.items():
                pred[k] = run(route=route, kind=kind)[0]
            errors.extend(
                [
                    close(run(route="flat")[0], pred["flat_b471"]),
                    close(pred["null_cell471"], pred["null_flat471"]),
                    close(pred["mean_cell471"], pred["mean_flat471"]),
                ]
            )
            for i, t in enumerate(when.tolist()):
                for k in ("flat_b471", *MODES):
                    close(path[i, : t + 2], pred[k][i, : t + 2])
            for size in range(1, 21):
                short = cells471(
                    a.prefix471(data, index, size), core, coef, init, when, size=size
                )
                assert short[1] == tags[:size] and torch.equal(short[0], path[:, :size])
        return path, tags

    path, tags = build(public, True)

    def repair(records):
        a.rank(prior_repair(records))
        clean = [a.flip(v[0], v[1]) for v in records]
        fixed, restored = build(clean, False)
        for src, original, expected in ((public, path, tags), (clean, fixed, restored)):
            replay, got = build(src, False)
            assert expected == got and torch.equal(replay, original)
        info["cell_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return a.study(seeds, experiment=research_c471)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
