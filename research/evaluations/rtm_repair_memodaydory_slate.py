"""SLATE. Test whether single-token protection persists after an actual step."""

import json
import math
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_cranse_cache as cache
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import unit

TOL = 1e-10
PROTECTED = (5, 6)


def advance(state, decay, beta, key, value):
    """Advance every head through all innovations without mutating the prefix."""
    state = state * decay.exp()[..., None, None]
    gates = beta.reshape(*value.shape[:-1], 1)
    for k, v, b in zip(key.unbind(1), value.unbind(1), gates.unbind(1), strict=True):
        error = v - (state * k[..., None]).sum(-2)
        state = state + k[..., None] * (b * error).unsqueeze(-2)
    return state


def step(net, previous, x):
    u, packed, decay, beta = cache._project(net, x)
    window = torch.cat((previous.tail, packed[:, None]), 1)
    v, k, q = cache._parts(net, window.transpose(1, 2))
    state = advance(previous.state, decay, beta, k, v)
    read = unit(q).repeat_interleave(state.size(1) // q.size(1), dim=1)
    raw = (state * read[..., None]).sum(-2) / math.sqrt(q.size(-1))
    gate = F.silu(net.linear(cache._MIX + "z_proj", u))
    grouped = net.norm((raw.flatten(1) * gate).reshape(len(x), q.size(1), -1))
    h = x + net.linear(
        cache._MIX + "out_proj", grouped.flatten(1) * net.w[cache._MIX + "norm.weight"]
    )
    output = net.layer(h[:, None], 1)[:, 0]
    return cache.Cache(window[:, 1:].clone(), state), output


def differences(left, right):
    err = (left - right).abs().flatten(1).amax(1)
    if not bool(torch.isfinite(err).all()):
        raise ArithmeticError("nonfinite difference")
    return err


def summarize(err):
    return {"max_abs": float(err.max()), "rows": int((err > TOL).sum())}


def check_clean(ctx, tokens, current, hidden):
    """Verify both layers against an independent full prefix + continuation."""
    net = ctx.net
    seq = torch.cat([ctx.prefix, torch.stack(tokens, 1)], 1)
    ref = net.layer(net.layer(seq, 0), 1)[:, -1]
    stored = cache.prepare(net, seq)
    errors = [
        differences(a, b)
        for a, b in (
            (ref, hidden),
            (stored.tail, current.tail),
            (stored.state, current.state),
        )
    ]
    err = torch.stack(errors).amax()
    if err > TOL:
        raise ArithmeticError("clean replay")
    return float(err)


def paths():
    yield from ((i,) for i in range(4, 32))
    yield from product(PROTECTED, repeat=2)


@torch.no_grad()
def audit(f, model):
    seed = model["seed"]
    ctx = f.j.q.context(seed, 80)
    x = f.j.features(torch.arange(80))
    t = torch.tensor(model["weights"]["pulse"], dtype=f.u.DT)
    plain = ctx.mem.previous
    states = {k: cache.Cache(plain.tail, f.write(ctx, x, t, seed, k)) for k in (0, 2)}
    initial = {"clean": plain, **states}
    rows = {}
    replay_error = 0.0
    for path in paths():
        memories = initial.copy()
        tokens = []
        for token in path:
            word = ctx.net.w["model.embed_tokens.weight"][token].expand(len(x), -1)
            tokens.append(word)
            output = {}
            for name, previous in memories.items():
                memories[name], output[name] = step(ctx.net, previous, word)
            if len(tokens) == 1:
                first = differences(output[2], output["clean"])
        replay_error = max(
            replay_error, check_clean(ctx, tokens, memories["clean"], output["clean"])
        )
        bare = differences(output[0], output["clean"])
        guarded = differences(output[2], output["clean"])
        rows["-".join(map(str, path))] = {
            "bare": summarize(bare),
            "guarded": summarize(guarded),
            "guarded_state": summarize(
                differences(memories[2].state, memories["clean"].state)
            ),
            "pair": summarize(differences(output[2], output[0])),
            "later_only": int(((first <= TOL) & (guarded > TOL)).sum())
            if len(path) == 2
            else 0,
        }
    return {
        "seed": seed,
        "tol": TOL,
        "clean_max": replay_error,
        "paths": rows,
        "target_ok": rows["4"]["pair"]["rows"] == 0,
        "first_ok": all(rows[str(i)]["guarded"]["rows"] == 0 for i in PROTECTED),
        "second_ok": all(
            v["guarded"]["rows"] == 0 for k, v in rows.items() if "-" in k
        ),
    }


if __name__ == "__main__":
    import rtm_repair_memodaydory_flint as f

    f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([audit(f, m) for m in models], sort_keys=True, allow_nan=False))
