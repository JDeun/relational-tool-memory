"""BASALT. Restore the clean recurrent trajectory after one transient read."""

import json

import rtm_repair_memodaydory_flint as f
import rtm_repair_memodaydory_slate as s
import torch
from rtm_repair_memodaydory_cranse_cache import Cache
from rtm_repair_memodaydory_flint import u

SEEDS = (1685101, 1685102, 1685103)


def propagate(delta, decay, beta, keys):
    current = delta * decay.exp()[..., None, None]
    gates = beta.reshape(len(keys), keys.size(1), keys.size(2), 1)
    for k, g in zip(keys.unbind(1), gates.unbind(1), strict=True):
        projected = (current * k[..., None]).sum(-2)
        current = current - k[..., None] * (g * projected).unsqueeze(-2)
    return current


def erase(ctx, previous, delta):
    _, packed, decay, beta = s.cache._project(ctx.net, ctx.mem.slot)
    taps = torch.cat([ctx.mem.previous.tail, packed[:, None]], 1).transpose(1, 2)
    _, keys, _ = s.cache._parts(ctx.net, taps)
    return Cache(previous.tail, previous.state - propagate(delta, decay, beta, keys))


def compare(actual, target):
    return s.summarize(s.differences(actual, target))


@torch.no_grad()
def trial(seed):
    x = f.j.features(torch.arange(80))
    ctx = f.j.q.context(seed, 80)
    t = 0.025 * torch.randn(
        22, dtype=u.DT, generator=torch.Generator().manual_seed(seed * 100 + 7)
    )
    before = ctx.mem.previous
    edited = f.write(ctx, x, t, seed, 0)
    clean, h0 = s.step(ctx.net, before, ctx.mem.slot)
    dirty, h1 = s.step(ctx.net, Cache(before.tail, edited), ctx.mem.slot)
    restored = erase(ctx, dirty, edited - before.state)
    raw = ctx.mem.offset + (before.state * ctx.mem.direction[..., None]).sum(-2)
    direct = f.g.end(ctx.net, ctx.mem, raw + f.effects(x, t))
    state = {"clean": clean, "persistent": dirty, "restore": restored, "direct": clean}
    out = {
        "seed": seed,
        "change": compare(h1, h0),
        "equivalent": compare(direct, h1),
        "post": {key: compare(val.state, clean.state) for key, val in state.items()},
        "trajectory": [],
    }
    for token in (5, 6, 4):
        word = ctx.net.w["model.embed_tokens.weight"][token].expand(80, -1)
        hidden = {}
        for k, previous in state.items():
            state[k], hidden[k] = s.step(ctx.net, previous, word)
        out["trajectory"].append(
            {
                k: {
                    "output": compare(h, hidden["clean"]),
                    "state": compare(state[k].state, state["clean"].state),
                }
                for k, h in hidden.items()
            }
        )
    return out


if __name__ == "__main__":
    u.setup()
    print(json.dumps([trial(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
