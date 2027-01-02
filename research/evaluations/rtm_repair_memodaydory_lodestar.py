"""LODESTAR. Eight checks under unknown sensor error and context polarity."""

import json
from functools import cache
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_caravel as c
import torch
from rtm_repair_memodaydory_forepeak import g
from rtm_repair_memodaydory_galleon import require

SEEDS = range(1610101, 1610106)
GRID = torch.tensor(
    list(product((0.125, 0.25, 0.375), (0.0, 0.25, 0.5, 0.75, 1.0))), dtype=g.DT
)
KINDS = ("single", "pair", "refresh", "copy")
T = torch.Tensor


class Context(NamedTuple):
    family: T
    log: T
    world: T
    signals: dict


def couple(h, a, draw):
    """Each row has four pairs. Singles use a fresh tool for every event."""
    H = draw[..., 0] < h[:, None, None]
    err = draw[..., 1] < a[:, None, None]
    static = H[:, :, :1]
    noise = err[:, :, :1]

    def bits(x):
        return x.flatten(1).long()

    return {
        "single": bits(H ^ err),
        "pair": bits(static ^ err),
        "refresh": bits(H ^ err),
        "copy": bits((static ^ noise).expand_as(H)),
    }


def context(seed, train):
    family = g.families(seed, 0 if train else 512, 512)
    rng = torch.Generator().manual_seed(seed * 100 + (36 if train else 46))
    world = torch.randint(0, 15, (len(family),), generator=rng)
    a, h = GRID[world].T
    draw = torch.rand(len(family), 4, 2, 2, dtype=g.DT, generator=rng)
    log = g.collect(family, 64, seed * 100 + (37 if train else 47))
    return Context(family, log, world, couple(h, a, draw))


def cohorts(training, seed):
    old = g.collect(training.family, 256, seed * 100 + 38)
    new = g.collect(training.family, 256, seed * 100 + 39)
    rng = torch.Generator().manual_seed(seed * 100 + 40)
    flipped = (
        torch.rand(*new.shape[:2], dtype=g.DT, generator=rng)
        < GRID[training.world, 1, None]
    )
    new[:, :, 1, :] ^= flipped[:, :, None].long()
    return g.history(old) / 256, g.history(new) / 256


def targets(test, seed):
    cases = c.draws(test.family, seed)
    rng = torch.Generator().manual_seed(seed * 100 + 49)
    flipped = (
        torch.rand(len(cases.index), generator=rng, dtype=g.DT)
        < GRID[test.world[cases.index], 1]
    ).long()
    return c.Cases(
        cases.index,
        cases.cell,
        cases.probes ^ flipped[:, None, None],
        cases.target ^ flipped,
    )


def features(bits, paired):
    signed = 2 * bits.double().mean(1) - 1
    different = (bits[:, 0::2] != bits[:, 1::2]).double().mean(1)
    one = torch.ones_like(signed)
    # Paired data: only disagreements distinguish equal counts of one.
    return torch.stack(
        (signed, signed.abs(), different if paired else one * 0, one * float(paired)), 1
    )


@cache
def table(paired):
    a, h = GRID.T
    if paired:
        prob = torch.stack(
            (
                (1 - h) * (1 - a) ** 2 + h * a**2,
                a * (1 - a),
                a * (1 - a),
                (1 - h) * a**2 + h * (1 - a) ** 2,
            )
        )
    else:
        q = a + (1 - 2 * a) * h
        prob = torch.stack(((1 - q) ** 2, q * (1 - q), q * (1 - q), q * q))
    indices = (torch.arange(256)[:, None] >> torch.arange(0, 8, 2)) & 3
    weights = prob[indices].prod(1)
    require(torch.allclose(weights.sum(0), torch.ones_like(h)), "Mass")
    return weights


def risk(bits, paired, neutral=0.2):
    if not 0 < neutral < 1:
        raise ValueError("Prior")
    index = bits @ (1 << torch.arange(8))
    h = GRID[:, 1]
    prior = torch.where(
        h == 0.5, h.new_tensor(neutral), h.new_tensor((1 - neutral) / 4)
    )
    mass = table(paired)[index] * prior
    return (mass * h).sum(1) / mass.sum(1)


def audit():
    strings = (torch.arange(256)[:, None] >> torch.arange(8)) & 1
    rows = []
    for paired, neutral in product((False, True), (0.2, 0.5)):
        belief = risk(strings, paired, neutral)
        require(
            (belief + risk(1 - strings, paired, neutral) - 1).abs().max() < 1e-14,
            "Symmetry",
        )
        x = features(strings, paired)
        for v in x.unique(dim=0):
            values = belief[(x == v).all(1)]
            require(values.max() - values.min() < 1e-14, "Sufficiency")
        mse = (table(paired) * (belief[:, None] - GRID[:, 1]) ** 2).sum(0)
        rows.append(
            {
                "paired": paired,
                "prior": neutral,
                "unique": len(x.unique(dim=0)),
                "mse": mse.tolist(),
            }
        )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
