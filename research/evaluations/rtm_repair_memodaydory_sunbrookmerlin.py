"""Use a mode-conditioned change in bit balance to modify state transitions."""

import json

import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_winterbayfinch as model
import torch
from rtm_repair_memodaydory_goldcedarheron import (
    calibrate,
    collect,
    describe,
    fingerprint,
)

SEEDS = range(396301001, 396301009)


def pressure(post, factor, reset, prior, f):
    effective = (1 - reset) * f + reset * (f * prior).sum(1, keepdim=True)
    balance = post.new_tensor([-1.0, 1.0])
    diff = post * (factor[:, :, None, None] - 1)
    effect = (diff * balance * (1 - 2 * effective)).sum((1, 3))
    norm = (post * (1 + factor[:, :, None, None])).sum((1, 3))
    return torch.where(
        norm > 0,
        effect / torch.where(norm > 0, norm, torch.ones_like(norm)),
        torch.zeros_like(norm),
    )


class Oriented(model.Joint):
    name = "oriented"

    def play(self, data, core, start, group, calls, rule, **opts):
        return run(data, core, start, group, model.Delayed(self, calls), rule, **opts)

    def rate(self, rule, alpha, gain, now, factor, info):
        return (rule == 1).to(alpha.dtype) + alpha * (rule == 3)

    def bias(self, rule, t, calls, h, info, alpha):
        sign = (rule == 2).to(h.dtype) - (rule == 4).to(h.dtype)
        return (sign * (t >= calls))[:, None] * h


def run(
    data,
    core,
    start,
    group,
    policy,
    rule,
    *,
    dense=False,
    invert=False,
    retain=False,
    log=None,
):
    # Only L and H are forwarded. The full joint is built in the test reference only.
    g = torch.tensor(group, dtype=torch.long)
    size = len(set(group))
    assert len(group) == 9 and set(group) == set(range(size))
    prior = start.new_tensor(arena.base.MASS)[None, :, None, None]
    left = start.sum(2)[:, None] * prior
    wire = arena.norm(start, 2)[:, None].expand(-1, size, -1, -1, -1).contiguous()
    scale, lag, fade = start.new_tensor(core[:3]).sigmoid() * start.new_tensor(
        [0.8, 0.8, 0.5]
    )
    theta = start.new_tensor(core[3:])
    outputs = []
    digests = []
    audit = []
    for t in range(data[3].shape[1]):
        obs, mask, tab = [data[j][:, t] for j in (3, 4, 5)]
        signs = data[1][:, t + 2 : t + 5, 40].flip(-1)
        if t and invert:
            wire = wire.flip(1)
        joint = conditional = None
        if dense:
            joint = left.unsqueeze(3) * wire[:, g] * obs[:, None]
            z = joint.sum((1, 2, 3, 4))
            joint = joint / z[:, None, None, None, None]
            post = joint.sum(3)
            raw = joint.sum(1)
        else:
            mass = wire * obs[:, None]
            weighted = left * mass.sum(3)[:, g]
            z = weighted.sum((1, 2, 3))
            post = weighted / z[:, None, None, None]
            conditional = arena.norm(mass, 3)
            raw = (collect(post, g, size).unsqueeze(3) * conditional).sum(1)
        assert z.min() > 0
        now = post.sum((2, 3))
        change = (now - left.sum((2, 3))).abs().sum(1)
        info = torch.stack(
            [torch.ones_like(z), 2 * z - 1, now.square().sum(1), change], 1
        )
        features = describe(left, post, raw, z, conditional, g, mask, tab, joint)
        answer, factor, alpha, gain = calibrate(policy.weights, z, info, features)
        rate = policy.rate(rule, alpha, gain, now, factor, info)
        assert rate.shape == alpha.shape and rate.min() >= 0 and rate.max() <= 1
        multiplier = 1 + rate[:, None] * (factor - 1)
        carried = post * multiplier[:, :, None, None]
        assert (carried.sum((1, 2, 3)) - 1).abs().max() < 1.0e-10
        if log is not None:
            log.append(
                torch.cat(
                    [
                        info,
                        gain[:, None],
                        alpha[:, None],
                        rate[:, None],
                        now,
                        factor,
                        carried.sum((2, 3)),
                        features[-1].flatten(1),
                    ],
                    1,
                )
            )
        reset = (fade * (info @ theta).sigmoid())[:, None, None, None]
        f = arena.base.switches(left, scale, lag, signs)[..., None].expand(
            -1, -1, -1, 2
        )
        h = pressure(post, factor, reset, prior, f)
        assert h.abs().max() <= 1.0 + 1.0e-12
        bias = policy.policy.bias(rule, t, policy.confirm, h, info, alpha)
        assert bias.abs().max() <= 1.0 + 1.0e-12
        redraw = (1 - reset) * carried + reset * prior * carried.sum(1, keepdim=True)
        expected = (redraw[..., 1] * (1 - f[..., 1]) + redraw[..., 0] * f[..., 0]).sum(
            1
        )
        expected = expected + bias * (redraw * f * (1 - f)).sum((1, 3))
        original = f
        f = f + bias[:, None, :, None] * f * (1 - f) * f.new_tensor([1.0, -1.0])
        assert f.min() >= 0 and f.max() <= 1
        if dense:
            joint = joint * multiplier[:, :, None, None, None]
            raw = joint.sum(1)
            after = (1 - reset[..., None]) * joint + reset[..., None] * prior[
                ..., None
            ] * raw[:, None]
            moved = arena.state.redistribute(
                after, left.new_full((len(left), 2), 0.1), True
            )
            switch = moved * f.unsqueeze(3)
            full = moved * (1 - f.unsqueeze(3)) + switch.flip(-1)
            left = full.sum(3)
            wire = arena.norm(collect(full, g, size), 3)
        else:
            # The redraw branch uses the common unnormalised wiring mass, independent of the new cause.
            v = 0.9 * conditional + 0.1 * arena.state.neighbor(conditional)
            raw = (collect(carried, g, size).unsqueeze(3) * conditional).sum(1)
            common = 0.9 * raw + 0.1 * arena.state.neighbor(raw)
            keep = (1 - reset) * carried
            draw = reset * prior

            def moved_by(prob, keep=keep, draw=draw, v=v, common=common):
                a = collect(keep * prob, g, size).unsqueeze(3)
                b = collect(draw * prob, g, size).unsqueeze(3)
                return a * v + b * common[:, None]

            updated = moved_by(1 - f) + moved_by(f).flip(-1)
            after = keep + draw * carried.sum(1, keepdim=True)
            left = after * (1 - f) + (after * f).flip(-1)
            assert (updated.sum(3) - collect(left, g, size)).abs().max() < 1.0e-10
            wire = arena.norm(updated, 3)
        assert (
            min(left.min(), wire.min()) >= 0
            and (left.sum((1, 2, 3)) - 1).abs().max() < 1.0e-10
        )
        assert (left[..., 1].sum(1) - expected).abs().max() < 1.0e-10
        if log is not None:
            log[-1] = torch.cat(
                [
                    log[-1],
                    post.flatten(1),
                    original[..., 0].flatten(1),
                    reset.flatten(1),
                    h,
                    bias,
                    left.sum(1).flatten(1),
                ],
                1,
            )
        outputs.append(answer)
        if retain:
            digests.append(fingerprint(left, wire, answer))
            audit.append((left, wire))
    return torch.stack(outputs, 1), digests, audit


def study(seeds):
    return model.study(seeds, Oriented())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
