"""Keep evidence for reuse, irrelevance, reversal and a fresh rule separately."""

import json

import numpy as np
import rtm_repair_memodaydory_opalplover as o
import torch

a, b, z, l, c, h = o.a, o.b, o.z, o.l, o.c, o.h
SEEDS = range(97301001, 97301004)
ARMS = (
    "mixture",
    "external",
    "adapter",
    "raw",
    "sign",
    "fixed",
    "remove",
    "reverse",
    "live",
    "probe",
    "probe_direct",
    "probe_raw",
)


def hypotheses(prior):
    assert np.array_equal(b.f.R, -b.f.R[::-1])
    blank = (b.f.R == 0).all(-1).astype(float)
    return np.stack(
        [0.55 * prior, 0.15 * blank, 0.15 * prior[::-1], 0.15 * b.s.a.PRIOR]
    )


def revise(mass, rows):
    like = np.log(rows).sum(0)
    return h.unit(mass * np.exp(like - like.max()))


def rawtable(k, prior, obs):
    return b.s.table(k, prior)[15 ^ b.f.index(obs)[:, None] ^ np.arange(16)]


def bonus(net, event, tab):
    post = b.e.posterior(net, event)[1]
    base = b.d.norm(post * tab[:, b.d.U])
    probs = b.t.possible(net, event)
    return 0.015 * abs((probs * (base - post)[:, None, None, :]).sum(-1)).sum(-1)


def assess(system, rng, u, mode):
    base, head, _D, net, rho, k, wires = system
    history, g = a.history(rng, wires, u)
    prior = b.s.trust(net, k, history, g)
    bank = {n: hypotheses(prior) for n in ARMS}
    live = prior
    rows = []
    for j in range(o.BLOCKS):
        tokens = o.batch(system, rng, mode)
        v, obs, event, x, _y, cue, args, plain = tokens
        out, acts, errors = {}, {}, []
        extra = bonus(net, event, rawtable(k, prior, obs)) if j < o.BLOCKS - 1 else 0.0
        for name in ARMS:
            weights = bank[name].sum(0)
            if name in ("fixed", "reverse"):
                weights = prior
            if name == "live":
                weights = live
            if not name.startswith("probe"):
                score, rec, err = o.decide(weights, name, system, tokens)
            else:
                err = 0.0
                if name == "probe_raw":
                    tab = rawtable(k, weights, obs)
                else:
                    rel = b.vec(rho * (weights @ b.f.R))
                    reads, value = o.projection(args, rel, cue, name == "probe_direct")
                    logits = a.replay(base, x, reads) @ head
                    err = float((logits - plain @ head).abs().max())
                    assert err < 1.0e-10 and torch.equal(
                        logits.sign(), (plain @ head).sign()
                    )
                    tab = b.probs(value.numpy())
                post = b.d.norm(b.e.posterior(net, event)[1] * tab[:, b.d.U])
                utility = b.t.utility(post, v.task, net, b.t.possible(net, event))
                rec = z.execute(v, event, b.t.choose(event, utility + extra))
                score = b.decode(net, rec, tab)
            out[name], acts[name] = score, rec.j
            errors.append(err)
            if name in ("fixed", "reverse", "remove"):
                continue
            obs_like = b.e.likelihood(net, k, rec, obs)
            if name == "live":
                live = o.advance(live, obs_like)
            else:
                bank[name] = revise(bank[name], obs_like)
        row = o.compare(v, out, acts, "mixture")
        for key, control in (("mixture", "external"), ("probe", "probe_direct")):
            assert np.array_equal(acts[key], acts[control])
            assert np.array_equal(
                c.take(out[key], v.task) >= 0, c.take(out[control], v.task) >= 0
            )
            assert np.array_equal(bank[key], bank[control])
        row.update(error=max(errors), masses=bank["mixture"].sum(-1).tolist())
        rows.append(row)
    return o.total(rows)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report(
        [o.trial(seed, assess) for seed in seeds], seeds, "mixture", o.N * o.BLOCKS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
