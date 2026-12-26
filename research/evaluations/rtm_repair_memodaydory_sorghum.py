"""SORGHUM. Score complete tool decisions on two temporary recurrent heads."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import rtm_repair_memodaydory_ash as a
import rtm_repair_memodaydory_bean as b
import rtm_repair_memodaydory_chia as c
import torch

DT = a.DT
MODES = {"double": 0, "bf16": 1 / 512, "center": 1 / 1024}


def design(rows):
    coef = torch.zeros((len(rows), 2, 3), dtype=DT)
    for i, t in enumerate(rows):
        for j, z in enumerate(t["difference"]):
            coef[i, j] = torch.tensor(z, dtype=DT)
    available = torch.tensor([len(t["choices"]) for t in rows])
    return coef, available


def encode(counts, mode):
    if mode not in MODES:
        raise ValueError("unknown precision")
    offset = 0.5 if mode == "center" else 0
    t = torch.tensor(
        [[float(c.belief(i)) - offset, float(c.belief(j)) - offset] for i, j in counts],
        dtype=DT,
    )
    return t if not MODES[mode] else t.bfloat16().to(DT)


def reader(design, values, mode, state=None):
    """Use two query heads with two value heads each. Restore the original scale."""
    coef, sizes = design
    q = coef.clone()
    if mode == "center":
        q[:, :, 0] += 0.5 * q[:, :, 1:].sum(-1)
    n = len(values)
    h = len(sizes)
    state = torch.zeros((n, 4, 3, 2), dtype=DT) if state is None else state.clone()
    state[:, ::2, 0, 0] = 1
    state[:, ::2, 1:, 0] = values[:, None]
    query = a.g.s.unit(q).repeat_interleave(2, dim=1).repeat(n, 1, 1)
    score = a.g.o.read(state.repeat_interleave(h, 0), query, None, "clean")[0][
        :, ::2, 0
    ]
    scaled = score.reshape(n, h, 2) * torch.sqrt(3 * ((q * q).sum(-1) + 1e-6))
    direct = q[None, :, :, 0] + (q[None, :, :, 1:] * values[:, None, None, :]).sum(-1)
    error = float((scaled - direct).abs().max())
    if not error <= 1e-6:
        raise ArithmeticError("unscaled read error")
    valid = torch.arange(1, 3)[None, :] < sizes[:, None]
    bounds = MODES[mode] * coef[:, :, 1:].abs().sum(-1) + 1e-6
    limit = 2 * bounds.masked_fill(~valid, 0).amax(dim=1)
    scores = torch.cat(
        (torch.zeros(n, h, 1, dtype=DT), scaled.masked_fill(~valid, -math.inf)), 2
    )
    top = scores.topk(2, dim=-1).values
    return scores.argmax(-1), (top[:, :, 0] - top[:, :, 1]) <= limit, error


def exact(count, entry):
    i, j = count
    vals = b.exact(c.belief(i), c.belief(j), entry["difference"])
    return vals.index(max(vals))


def repair(rows, counts, ids, uncertain):
    fixed = ids.clone()
    for i, j in uncertain.nonzero().tolist():
        fixed[i, j] = exact(counts[i], rows[j])
    return fixed


def evaluate(rows):
    planes = design(rows)
    stats = {mode: Counter() for mode in MODES}
    peak = dict.fromkeys(MODES, 0.0)
    for i in range(129):
        counts = [(i, j) for j in range(129)]
        want = torch.tensor([[exact(p, row) for row in rows] for p in counts])
        for mode in MODES:
            got, uncertain, err = reader(planes, encode(counts, mode), mode)
            fixed = repair(rows, counts, got, uncertain)
            if not torch.equal(fixed, want):
                raise ArithmeticError("undetected decision mismatch")
            peak[mode] = max(peak[mode], err)
            stats[mode].update(
                {
                    "all": got.numel(),
                    "changed": int((want != got).sum()),
                    "recheck": int(uncertain.sum()),
                    "after": int((want != fixed).sum()),
                    "plans_changed": int((want != got).any(dim=1).sum()),
                }
            )
    return {"stats": stats, "read_error": peak}


if __name__ == "__main__":
    a.t.setup()
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())["contexts"]),
            sort_keys=True,
            allow_nan=False,
        )
    )
