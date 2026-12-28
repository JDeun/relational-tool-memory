"""A lossless test for one hidden sign interaction, with a missing-edge counterexample."""

import json
import math
from fractions import Fraction as Q
from itertools import combinations, product

import numpy as np
import rtm_repair_memodaydory_greenmerlin as green
import torch

f = green.f
SEEDS = range(101101001, 101101007)
RATES = (Q(1, 2), Q(3, 4), Q(7, 10))


def exact(rho):
    space = list(product((-1, 1), repeat=4))

    def law(tau):
        rules = [r for r in space if math.prod(r) == tau]
        return [
            sum(
                math.prod((1 + rho * x * y) / 2 for x, y in zip(r, s, strict=True))
                for r in rules
            )
            / 8
            for s in space
        ]

    a, b = law(1), law(-1)
    for n in range(1, 4):
        for ix in combinations(range(4), n):
            for p in (a, b):
                assert (
                    sum(
                        z * math.prod(s[i] for i in ix)
                        for z, s in zip(p, space, strict=True)
                    )
                    == 0
                )
    tv = sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2
    acc = sum(max(a[i : i + 2]) for i in range(0, 16, 2))
    assert tv == rho**4 and acc == (1 + tv) / 2
    return [str(t) for t in (tv, acc, acc - Q(1, 2))]


def rules(tau):
    v = f.f.R
    return ((v.prod(1) == tau).astype(float)) / 8


def trial(seed):
    rng = np.random.default_rng(seed)
    _, _, base, _ = f.b.i.j.r.init(seed)
    bits = f.c.drawsign(rng, (64, 4))
    x, _ = f.l.extended(rng, bits, 8)
    args, plain = f.a.layer_inputs(base, x)
    factors = np.column_stack((f.PRODUCT[:, :3], f.f.S.prod(1)))
    cues = np.column_stack((f.ring(bits)[:, :3], bits.prod(1)))
    errors = []
    for rate in RATES:
        rho = float(rate)
        both = []
        for tau in (1, -1):
            weights = np.tile(rules(tau), (64, 1))
            feat, _ = green.features(weights, rho)
            zero = f.memory.circuit(args, f.b.vec(feat), 1.0)[1]
            both.append(zero)
            ref = f.t.tables(f.f.kernel(rho), weights, bits)
            feat[:, -1, 1] = np.arctanh(tau * rho**4)
            value = f.b.vec(feat)
            y, z, state, _ = f.memory.circuit(args, value, 0.0)
            _, other, clean, _ = f.memory.circuit(args, value, 0.0, True)
            n = f.memory.m.normal(args[0][:, 6])
            errors.extend(
                [
                    float((z - other).abs().max()),
                    float((state - clean - f.memory.w.outer(n, z)).abs().max()),
                ]
            )
            hidden = f.a.replay(base, x, y)
            assert torch.equal(hidden.sign(), plain.sign())
            errors.append(float((plain - hidden).abs().max()))
            table = f.prob.unit(
                np.exp(
                    (bits * z.numpy()[:, :, 0]) @ f.f.S.T
                    + (cues * z.numpy()[:, :, 1]) @ factors.T
                )
            )
            errors.append(float(abs(ref - table).max()))
        assert torch.equal(*both)
    assert max(errors) < 1e-10
    return max(errors)


def lost():
    edge = f.PRODUCT[:, 3]
    tab = (1 + 0.5 * edge) / 16
    moments = tab @ np.column_stack((f.f.S, f.PRODUCT[:, :3], f.f.S.prod(1)))
    assert not moments.any()
    return float(abs(tab - 1 / 16).sum() / 2)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return {
        "exact": [exact(q) for q in RATES],
        "lost": lost(),
        "errors": [trial(s) for s in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
