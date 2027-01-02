"""MARIGOLD. Stagger direct scores across BF16 rounding grids."""

import json
from collections import Counter

import rtm_repair_memodaydory_foxglove as fox
import rtm_repair_memodaydory_primrose as p
import torch

v = p.v
d = p.d
NETS = tuple(range(1796101, 1796105))
SEED = 1796301


def moments(n):
    rng = torch.Generator().manual_seed(SEED)
    p = torch.rand(n, 4, generator=rng, dtype=d.DT)
    p /= p.sum(-1, keepdim=True)
    return p @ p.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def stagger(z):
    gate = z.new_tensor([1.0, 2.0 ** (1 / 3), 2.0 ** (2 / 3), 1.0]).reshape(1, 1, 4)
    return z * gate, gate


@torch.no_grad()
def evaluate():
    m = moments(256)
    counts = {k: Counter() for k in ["direct", "scaled", "0", "2", "4"]}
    peak = {k: 0.0 for k in counts}
    for seed in NETS:
        stack, f, taps, hidden, saved = p.probe(seed)
        values = [[v.j.h.scores(row, q) for q in f.tolist()] for row in m.tolist()]
        truth = torch.tensor(values, dtype=d.DT)
        expected = torch.tensor(
            [[int(v.j.h.choice(u)[0]) for u in row] for row in values]
        )
        direct = v.j.columns(m) @ f.T
        scores = direct.transpose(1, 2)
        # Supply an implicit unit denominator for the shared audit code.
        z = torch.cat((scores, torch.ones_like(scores[..., :1])), dim=-1)
        summary, err = fox.audit(z, torch.ones_like(z), m, f, expected, truth, True)
        counts["direct"].update(summary)
        peak["direct"] = max(peak["direct"], err)
        stretched, gain = stagger(z)
        summary, err = fox.audit(stretched, gain, m, f, expected, truth, True)
        counts["scaled"].update(summary)
        peak["scaled"] = max(peak["scaled"], err)
        for k, layer, tap in zip(d.a.t.SITES, stack.nets, taps, strict=True):
            z, gate = v.gated(layer, tap, taps[0][2], m)
            summary, err = fox.audit(z, gate, m, f, expected, truth)
            counts[str(k)].update(summary)
            peak[str(k)] = max(peak[str(k)], err)
        v.j.no_patch(stack, taps, hidden, saved)
    return {"nets": NETS, "seed": SEED, "counts": counts, "max_error": peak}


if __name__ == "__main__":
    d.setup()
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
