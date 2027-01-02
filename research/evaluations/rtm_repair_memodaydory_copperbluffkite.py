"""Price a recheck by the change of the joint distribution missed by averaging."""

import json
from typing import ClassVar

import numpy as np
import rtm_repair_memodaydory_oakhillsiskin as base_trial
import torch
from rtm_repair_memodaydory_cloudgateibis import base
from rtm_repair_memodaydory_oakhillsiskin import (
    EPS,
    a,
    b,
    choose,
    decide,
    e,
    gain,
    linear,
    threshold,
)

SEEDS = range(348301001, 348301009)


def covariance(q, u, v):
    mixed = q * u + (1 - q) * v
    r = q * (1 - q) * (u - v)
    assert (r - q * (u - mixed)).abs().max() < 1e-10
    assert (r + (1 - q) * (v - mixed)).abs().max() < 1e-10
    assert r.square().sum(-1).max() <= 0.125 + 1.0e-10
    return r


def preview(snapshot, mask, regular, menus, parts, core, signs, gamma):
    # Seven possible observations. Only the current sign and two preceding ones are needed.
    state, w = snapshot
    x = torch.from_numpy(state)
    p = torch.cat(parts[:2])
    source = [regular[0]] + [ev for menu in menus for ev, _ in menu]
    obs = torch.from_numpy(
        np.stack([np.stack([ev, a.q.swap(ev, mask)]) for ev in source])
    )
    raw = x[None] * obs[:, None, None]
    z = raw.sum((2, 3, 4, 5))
    weight = z * p.new_tensor([w, 1 - w])
    prob = weight.sum(1)
    q = weight / prob[:, None].clamp_min(1.0e-100)
    assert (prob[1:].reshape(3, 2).sum(1) - prob[0]).abs().max() < 1e-10
    post = raw / z[..., None, None, None, None].clamp_min(1.0e-100)
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    now = post.sum((3, 4, 5))
    previous = x.sum((2, 3, 4))
    feat = torch.stack(
        [
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(-1),
            (now - previous).abs().sum(-1),
        ],
        -1,
    )
    rate = (fade * (feat @ p.new_tensor(core[3:])).sigmoid())[
        ..., None, None, None, None
    ]
    prior_mass = p.new_tensor(base.MASS)[:, None, None, None]
    after = (1 - rate) * post + rate * prior_mass * post.sum(2, keepdim=True)
    moved = 0.9 * after + 0.05 * (
        after[:, :, :, :, base.GROUP[1]] + after[:, :, :, :, base.GROUP[2]]
    )
    hist = p.new_tensor([2 * int(s) - 1 for s in signs[::-1]])[None].expand(2, -1)
    orig = base.switches(p, scale, lag, hist)
    diff = q[:, 0] - parts[2].sigmoid()
    delta = torch.stack([diff, -diff], 1)[:, :, None, None]
    forecasts = []
    contrasts = []
    for strength in (gamma, 0):
        f = b.modify(orig[None], delta, strength)[..., None, None]
        # The compact projection keeps this marginal.
        next_state = ((1 - f) * moved + f * moved.flip(-1)).sum(2)
        mixed = (next_state * q[..., None, None, None]).sum(1).flatten(1)
        assert (mixed.sum(-1)[prob > 0] - 1.0).abs().max() < 1e-10
        forecasts.append(mixed)
        contrast = covariance(
            q[:, 0:1], next_state[:, 0].flatten(1), next_state[:, 1].flatten(1)
        )
        contrasts.append(contrast)
    distance = torch.stack(
        [(m[1:] - m[:1]).square().sum(-1) for m in contrasts + forecasts], 1
    )
    avg = ((prob[1:, None] / prob[0]) * distance).reshape(3, 2, 4).sum(1)
    return {
        "future": avg.tolist(),
        "marginal": forecasts[0].tolist(),
        "contrast": contrasts[0].tolist(),
    }


def roll(data, core, kind, parts, gamma):
    yes, no, initial = parts
    inputs = [
        torch.cat([yes, no]),
        *(None if x is None else torch.cat([x, x]) for x in data[1:]),
    ]
    logits = initial
    levels = []
    marginals = []
    contrasts = []

    def update(f, score, alpha, effect, state, obs, **kwargs):
        nonlocal logits
        w = logits.sigmoid()[:, None]
        u, v = state.sum(1).flatten(1).chunk(2)
        marginals.append(w * u + (1 - w) * v)
        contrasts.append(covariance(w, u, v))
        left, right = (state * obs[:, None]).sum((1, 2, 3, 4)).log().chunk(2)
        logits = logits + (left - right)
        diff = logits.sigmoid() - initial.sigmoid()
        levels.append(logits.sigmoid())
        return b.modify(f, torch.cat([diff, -diff])[:, None, None], alpha)

    y = b.forward(inputs, core, kind, gamma, op=update)
    w = torch.stack(levels, 1)
    return (
        e.mix(y, w),
        w,
        {"marginal": torch.stack(marginals, 1), "contrast": torch.stack(contrasts, 1)},
    )


def budget(values, fraction=0.75):
    # Strict threshold. No tie splitting. Do not require scarce calls to be spent.
    options = [EPS] + [float(x) for x in sorted(set(values)) if x > EPS]
    target = len(values) * fraction

    def order(cut):
        count = sum(float(v) > cut for v in values)
        return abs(count - target), count, cut

    cut = min(options, key=order)
    n = order(cut)[1]
    bigger = [float(x) for x in values if x > cut]
    if bigger and cut > EPS:
        mid = (cut + min(bigger)) / 2
        if order(mid)[1] == n:
            cut = mid
    return cut, n


class Covariance(base_trial.Design):
    rules: ClassVar = {
        **base_trial.Design.rules,
        "average": ("trust", 2, "memory", 3),
        "direct": ("direct", 2, "memory", 3),
        "direct_self": ("direct", 2, "adjust", 3),
    }
    extra = (*base_trial.Design.extra, "unpriced")
    project = staticmethod(preview)
    roll = staticmethod(roll)
    fraction = 0.75

    def calibrate(self, train, weights):
        data = [self.predict(info["tables"], info["t"], weights) for _, info in train]
        controls = {
            key: budget([max(scores[key]) for scores in data], self.fraction)
            for key in self.rules
        }
        calls = controls["trust"][1]
        cut, n = threshold([gain(info["tables"]["trust"]) for _, info in train], calls)
        return {
            "cut": cut,
            "matched": n,
            "planned": calls,
            "controls": controls,
            "fraction": self.fraction,
        }

    def choices(self, tables, t, old, learned):
        scores = self.predict(tables, t, learned["weights"])
        main = tables["trust"]
        best = choose(main, scores["trust"])
        gates = learned["gate"]["controls"]
        actions = {
            k: decide(tables[self.rules[k][0]], v, gates[k][0])
            for k, v in scores.items()
        }
        frozen = linear(self.features(main, t, 1), learned["weights"]["trust"])
        actions.update(
            fixed=decide(main, frozen, gates["trust"][0]),
            always=best,
            calculator=old,
            rate=best if gain(main) > learned["gate"]["cut"] else -1,
            unpriced=decide(main, scores["trust"]),
        )
        return actions


def study(seeds):
    return base_trial.study(seeds, Covariance())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
