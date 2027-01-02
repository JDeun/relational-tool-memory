"""Blind, finite two-channel simulation inside the Dory delta-product recurrence."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_delta import correction
from rtm_repair_memodaydory_inner import Edit, factors
from rtm_repair_memodaydory_model import recurrent

REG = "e93e0127305a346c7104b48074bfaea479a18747"
LEVELS = ((-1, 1), (-1, 1), (0, 1), (-1, 1), range(3), range(3), (0, 1, 4), range(8))
META = {
    "registration": REG,
    "synthetic": True,
    "arms": [
        "base",
        "alwaysRepeat",
        "gatedRaw",
        "gatedOnce",
        "gatedRepeat",
        "directRule",
        "directClosed",
    ],
    "layout": "Rows: old A, old B, prior high, pulse sign, cosine index, size index, update count, angle index. Scores: reader, row, A/B. No current reliability state or true label.",
}


def observations():
    return np.array(list(product(*LEVELS)), np.int64)


def project(rows):
    if (
        rows.dtype != np.int64
        or rows.ndim != 2
        or not len(rows)
        or rows.shape[1] != 8
        or not all(
            np.isin(col, choices).all()
            for col, choices in zip(rows.T, LEVELS, strict=True)
        )
    ):
        raise ValueError("Expected finite grid levels for both relays")
    old, other, high, pulse, cos, size, length, angle = torch.from_numpy(rows.copy()).T
    r = torch.tensor([0.0, 0.5, 0.875], dtype=torch.float64)[cos]
    h = (size.double() + 1) * 0.0125
    perpendicular = (1 - r.square()).sqrt()
    # Two basis writes initialize S; the raw A and B reads of S have margins
    # old*h and other*h. Correct for Dory's key normalization epsilon.
    q = torch.zeros((len(rows), 9, 1, 2), dtype=torch.float64)
    k = q.unsqueeze(2).clone()
    v = torch.zeros_like(k)
    beta = torch.zeros_like(k[..., 0])
    decay = torch.zeros_like(q[..., 0])
    k[:, 0, 0, 0, 0] = 1
    k[:, 1, 0, 0, 1] = 1
    v[:, 0, 0, 0] = torch.stack([old * h, torch.ones_like(r)], -1) * math.sqrt(1.000001)
    v[:, 1, 0, 0] = (
        torch.stack([h * (other - r * old), 1 - r], -1)
        / perpendicular[:, None]
        * math.sqrt(1.000001)
    )
    beta[:, :2] = 1
    k[:, 2, 0, 0] = torch.stack([r, perpendicular], -1)
    k[:, 3, 0, 0, 0] = 1
    phi = angle.double() * (math.pi / 8)
    k[:, 4:8, 0, 0] = torch.stack([phi.cos(), phi.sin()], -1)[:, None]
    active = torch.arange(4)[None, :] < length[:, None]
    beta[:, 4:8, 0, 0] = 0.5 * active
    decay[:, 4:8, 0] = math.log(0.98) * active.double()
    q[:, 3, 0, 0] = q[:, 7, 0, 0] = 1
    q[:, 8, 0] = k[:, 2, 0, 0]
    return (q, k, v, decay, beta), (old, other, high, pulse, r, h, length, phi)


def predict(rows):
    data, levels = project(rows)
    q, k, _v, decay, beta = data
    old, other, high, pulse, r, h, length, phi = levels
    base = recurrent(*data)
    prior = base[:, 7:, 0, 0]
    gate = (high == 1) & (old != pulse)
    when = torch.full_like(old, 3)
    neighbor = k[:, 2, 0]

    def read(use, protect, reproject):
        change = torch.zeros_like(base[:, 0])
        change[:, 0, 0] = pulse.double() * 0.05 * use
        edit = Edit(0, when, when, when - 1, change, protect, reproject)
        left, value = factors(k, base, edit)
        delta = correction(
            q,
            k,
            decay,
            beta,
            when,
            left,
            value,
            neighbor=neighbor if reproject else None,
        )
        return prior + delta[:, 7:, 0, 0]

    # In two dimensions, the projected address lies on a one-dimensional
    # line. Each repeated contraction therefore has one scalar eigenvalue.
    orth = (1 - r.square()).sqrt()
    dot = orth * phi.cos() - r * phi.sin()
    factor = 0.98 * (1 - 0.5 * dot.square() / 1.000001)
    budget = 0.05 * torch.sqrt((1 + h.square()) / 1.000001).clamp(max=1)
    closed = prior.clone()
    closed[:, 0] += (
        budget * pulse * gate * factor.pow(length) * orth / math.sqrt(2.000002)
    )
    direct = torch.stack([torch.where(gate, pulse, old), other], 1).double()
    scores = torch.stack(
        [
            prior,
            read(old != pulse, True, True),
            read(gate, False, False),
            read(gate, True, False),
            read(gate, True, True),
            direct,
            closed,
        ]
    )
    rolled = read(torch.zeros_like(gate), True, True)
    return {"scores": scores.numpy(), "restored": rolled.numpy()}


def run(command, folder, digest=None):
    path = folder / "relayedit.json"
    if command == "freeze":
        rows = observations()
        io.save(path, META, {"rows": rows, **predict(rows)})
        return
    if command != "verify" or not digest:
        raise ValueError("Need a sealed raw archive")
    raw = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Different registration")
    np.testing.assert_array_equal(raw["rows"], observations(), strict=True)
    from rtm_repair_memodaydory_relaycheck import verify
    from rtm_repair_memodaydory_relaygrade import grade

    audit = verify(raw)
    if not audit["reproduced"]:
        raise ArithmeticError("Unverified simulation")
    return {"seal": digest, "audit": audit, "result": grade(raw)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("digest", nargs="?")
    a = p.parse_args()
    result = run(a.command, a.folder, a.digest)
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
