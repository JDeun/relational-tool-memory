"""JASMINE. Use two value heads for one read and preserve the original recurrent state."""

import json
import sys
from collections import Counter
from pathlib import Path

import rtm_repair_memodaydory_dahlia as d
import rtm_repair_memodaydory_heather as h
import torch

a = d.a
TOL = 1e-12


def columns(m):
    """Three expected signed utilities for current, verified R and verified C."""
    x, y, z = m.unbind(1)
    one = torch.ones_like(x)
    return torch.stack((m, torch.stack((one, z, y), 1), torch.stack((z, one, x), 1)), 1)


def internal(state, r, m):
    """Preserve the first two value heads' shared native query at layer zero."""
    n, b = len(m), len(state)
    q = a.g.s.unit(r)
    gain = q[:, 0].abs().sum(-1)
    if not (gain > 0).all():
        raise ValueError("zero context")
    q = q.repeat_interleave(2, 1)
    work = state.expand(n, -1, -1, -1, -1).clone()
    mat = columns(m)
    work[:, :, 0, :, :] = mat[:, None, :2].transpose(-1, -2)
    work[:, :, 1, :, 0] = mat[:, None, 2]
    raw = a.g.o.read(work.flatten(0, 1), q.repeat(n, 1, 1), None, "clean")[0]
    return raw.reshape(n, b, -1)[:, :, :3] * (3**0.5 / gain)[None, :, None]


def decide(scores):
    val = scores.abs()
    val[:, :, 1:] -= 1 / 16
    idx = val.argmax(2)
    leading = val.topk(2, dim=2).values
    picked = scores.gather(2, idx.unsqueeze(-1)).squeeze(-1)
    close = (leading[:, :, 0] - leading[:, :, 1] <= TOL) | (picked.abs() <= TOL)
    return 2 * idx + (picked > 0).long(), close


def check(tap, q0, m, reference, expected):
    state = tap[-1]
    snapshot = state.clone()
    scores = internal(state, q0, m)
    if not torch.equal(snapshot, state):
        raise ArithmeticError("temporary write altered base state")
    err = float((scores - reference).abs().max())
    if not err <= TOL:
        raise ArithmeticError("projection error")
    got, uncertain = decide(scores)
    adjustment = int((got != expected).sum())
    for i, j in uncertain.nonzero().tolist():
        f = d.direction(q0[j : j + 1])[0].tolist()
        got[i, j] = int(h.choice(h.scores(m[i].tolist(), f))[0])
    return Counter(
        {
            "contexts": expected.numel(),
            "max_error_count": int(err > TOL),
            "recheck": int(uncertain.sum()),
            "before": adjustment,
            "different_action": int((got // 2 != expected // 2).sum()),
            "different_code": int((got != expected).sum()),
        }
    ), err


def no_patch(stack, taps, hidden, cache):
    y = taps[0][0]
    for site, net, tap, old in zip(a.t.SITES, stack.nets, taps, cache, strict=True):
        x, u, r, state = tap
        if not torch.equal(y, x) or not torch.equal(state, old.state):
            raise ArithmeticError("ordinary stream changed")
        y = a.g.emit(net, site, y, u, r, state, Counter())
    if not torch.equal(y, hidden):
        raise ArithmeticError("final hidden state changed")


@torch.no_grad()
def evaluate(est, inputs, stored):
    totals = {k: Counter() for k in a.t.SITES}
    peak = 0
    for i, seed in enumerate(d.SEEDS):
        stack, f, taps, hidden, caches = d.prepare(seed)
        begin = i * d.BATCH
        end = begin + d.BATCH
        if f.tolist() != inputs["contexts"][begin:end]:
            raise ArithmeticError("context changed")
        q0 = taps[0][2]
        for n, rows in est.items():
            for method in h.p.METHODS:
                m = torch.tensor([p[method] for p in rows], dtype=d.DT)
                ref = columns(m) @ f.T
                fixed = stored["predictions"][n][method]
                expected = torch.tensor(
                    [list(map(int, row[begin:end])) for row in fixed]
                )
                for site, tap in zip(a.t.SITES, taps, strict=True):
                    result, err = check(tap, q0, m, ref.transpose(1, 2), expected)
                    peak = max(peak, err)
                    totals[site].update(result)
        no_patch(stack, taps, hidden, caches)
    return {
        "sites": totals,
        "max_abs": peak,
        "hidden_rows": len(inputs["contexts"]),
        "hidden_mismatch": 0,
    }


if __name__ == "__main__":
    d.setup()
    print(
        json.dumps(
            evaluate(*(json.loads(Path(v).read_text()) for v in sys.argv[1:])),
            sort_keys=True,
            allow_nan=False,
        )
    )
