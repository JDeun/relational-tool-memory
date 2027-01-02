"""VERBENA. Cancel a gated read's common normalization with a fourth column."""

import json
import sys
from collections import Counter
from pathlib import Path

import rtm_repair_memodaydory_jasmine as j
import rtm_repair_memodaydory_lavender as l
import torch
import torch.nn.functional as F

DT = j.d.DT
U = 1 / 256
EPS = 1e-10


def gated(layer, tap, q0, m):
    _, u, _, state = tap
    n, b = len(m), len(q0)
    q = j.a.g.s.unit(q0).repeat_interleave(2, dim=1)
    work = state.expand(n, -1, -1, -1, -1).clone()
    matrix = j.columns(m)
    work[:, :, 0] = matrix[:, None, :2].transpose(-1, -2)
    work[:, :, 1, :, 0] = matrix[:, None, 2]
    work[:, :, 1, :, 1] = q0[None, :, 0].sign()
    raw = j.a.g.o.read(work.flatten(0, 1), q.repeat(n, 1, 1), None, "clean")[0]
    gate = F.silu(layer.linear(j.a.g.cache._MIX + "z_proj", u))
    z = layer.norm((gate[None] * raw.reshape(n, b, 8)).reshape(n, b, 2, 4))
    return z[:, :, 0], gate[None, :, :4]


def recover(z, gate, low):
    eps = EPS + (2 * U / (1 - U) if low else 0.0)
    if low:
        z = z.bfloat16().to(DT)
    bad = (~torch.isfinite(z) | ~torch.isfinite(gate) | (gate == 0)).any(-1)
    if low:
        # Treat even a rounded zero as uncertified instead of assuming a relative bound.
        bad |= (z.abs() < torch.finfo(torch.bfloat16).tiny).any(-1)
    unscaled = z / gate
    denom = unscaled[:, :, 3:]
    scores = unscaled[:, :, :3] / denom
    bad |= (denom.squeeze(2) <= 0) | ~torch.isfinite(scores).all(-1)
    scores = scores.masked_fill(bad[:, :, None], 0)
    value = scores.abs()
    value[:, :, 1:] -= 1 / 16
    top = value.topk(2, dim=2).values
    a = value.argmax(2)
    label = scores.gather(2, a.unsqueeze(-1)).squeeze(-1)
    flags = bad | (top[:, :, 0] - top[:, :, 1] <= 2 * eps) | (label.abs() <= eps)
    return 2 * a + (label > 0).long(), flags, bad, scores, eps


def verify(z, gate, low, values, contexts, ref):
    ids, flags, bad, scores, eps = recover(z, gate, low)
    expected = (j.columns(values) @ contexts.T).transpose(1, 2)
    error = (scores - expected).abs().amax(-1).masked_fill(bad, 0)
    if not bool((error <= eps).all()):
        raise ArithmeticError("rounding bound exceeded")
    wrong = ids != ref
    for i, k in flags.nonzero().tolist():
        ids[i, k] = int(
            j.h.choice(j.h.scores(values[i].tolist(), contexts[k].tolist()))[0]
        )
    return Counter(
        {
            "reads": ids.numel(),
            "different": int(wrong.sum()),
            "fallback": int(flags.sum()),
            "bad": int(bad.sum()),
            "after": int((ids != ref).sum()),
            "after_axis": int((ids // 2 != ref // 2).sum()),
        }
    ), float(error.max())


@torch.no_grad()
def evaluate(fits, probes, stored):
    totals = {}
    peak = Counter()
    for i, seed in enumerate(l.SEEDS):
        stack, contexts, taps, hidden, caches = l.prepare(seed)
        start = i * l.BATCH
        end = start + l.BATCH
        if contexts.tolist() != probes["contexts"][start:end]:
            raise ArithmeticError("probe drift")
        for method in ("weighted", "edited"):
            m = torch.tensor([v["mix"] for v in fits[method]], dtype=DT)
            fixed = stored["predictions"][method]["mix"]
            ref = torch.tensor([list(map(int, s[start:end])) for s in fixed])
            for site, layer, tap in zip(j.a.t.SITES, stack.nets, taps, strict=True):
                prev = tap[-1].clone()
                z, gate = gated(layer, tap, taps[0][2], m)
                if not torch.equal(tap[-1], prev):
                    raise ArithmeticError("ordinary state changed")
                for low in (False, True):
                    tag = f"{method}_{site}_" + ("bf16" if low else "double")
                    counts, error = verify(z, gate, low, m, contexts, ref)
                    totals.setdefault(tag, Counter()).update(counts)
                    peak[tag] = max(peak[tag], error)
        j.no_patch(stack, taps, hidden, caches)
    return {
        "summary": totals,
        "error": peak,
        "hidden": len(probes["contexts"]),
        "hidden_changed": 0,
    }


if __name__ == "__main__":
    j.d.setup()
    print(
        json.dumps(
            evaluate(*(json.loads(Path(x).read_text()) for x in sys.argv[1:])),
            sort_keys=True,
            allow_nan=False,
        )
    )
