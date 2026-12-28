"""Retain evidence mass even when net agreement with the current device is small."""

import json

import numpy as np
import rtm_repair_memodaydory_rubyplover as e
import torch

b, learn, fit = e.b, e.learn, e.fit
SEEDS = range(106101001, 106101005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "calibrated",
    "tree",
    "eleven",
    "no_feedback",
    "fullgate",
    "learned",
    "strict",
    "magnitude",
    "remove",
    "reverse",
    "output",
    "top",
)


def channel(system, tokens, p, name, params, pre):
    if name not in ("memory", "external", "no_feedback", "fullgate", "strict"):
        return e.channel(
            system, tokens, p, "memory" if name == "learned" else name, params, pre
        )
    dev, _obs, event, x, cue, args, plain = tokens
    base, head, _, net, rho, _k, _ = system
    q = b.e.posterior(net, event)[1]
    a, z, impact = learn.route.signals(
        p, rho, cue.numpy(), q, b.t.target(net, dev.task)
    )
    sig = (a, np.sign(a) + z, impact)
    rule = (0.32 if name == "strict" else 0.18, 0, 1.0)
    if name in ("no_feedback", "fullgate"):
        on, val = learn.route.choose(None, sig, rule, True)
        if name == "no_feedback":
            return learn.route.table(len(p), on, val), 0.0
        tab = np.full((len(p), 16), 1 / 16)
        if on.any():
            tab[on] = e.gen.tab(a[on], 1)
        return tab, 0.0
    general, tab, _, _ = learn.route.circuit(
        args, sig, rule, name == "external", pre=pre
    )
    logits = fit.a.replay(base, x, general) @ head
    err = float(abs(logits - plain @ head).max())
    assert err < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
    return tab, err


def block(*args):
    return e.block(*args, reader=channel)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return e.d.report(
        [e.trial(s, arms=ARMS, executor=block) for s in seeds], seeds, ARMS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
