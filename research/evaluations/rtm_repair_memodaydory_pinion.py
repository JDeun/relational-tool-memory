"""PINION. Synthetic channel selection and matched dense Dory control.

An adjacent pair supplies slots A and B. Both slots are used in training.
Each evaluation pair is queried with both roles and both bank signs.
"""

import json

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(994501, 994509)
TOL = 1e-9
RANK_TOL = 1e-10
RIDGE = 0.1
ROOT = "model.layers.3."


def _unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    return x / torch.where(norm > 0, norm, 1.0)


def _parts(net, x):
    u = net.norm(x) * net.w[ROOT + "norm.weight"]
    up = net.w[ROOT + "mixer.up_proj.weight"]
    down = net.w[ROOT + "mixer.down_proj.weight"]
    return u, up, down


def _target(x):
    projection = x[:, :-1].mean(1) @ x.new_tensor([1, -1] * 4)
    return torch.where(projection > 0, 1.0, -1.0).to(x)


def _choose(net, train, y):
    u, up, _ = _parts(net, train[:, :-1])
    features = _unit(torch.relu(u @ up.T).square().mean(1))
    salience = (features * y[:, None]).mean(0)
    order = torch.argsort(salience, descending=True, stable=True)
    # Global descending order, lower index first on ties, disjoint tails.
    if len(order) < 8:
        raise ValueError("Need eight distinct channels")
    return torch.stack((order[:4], order[-4:]))


def _run(net, x, channels, sparse):
    u, up, down = _parts(net, x[:, :-1])
    if sparse:
        z = torch.bmm(u, up[channels].transpose(1, 2))
        update = torch.bmm(torch.relu(z).square(), down.T[channels])
    else:
        mask = u.new_zeros(len(x), len(up))
        mask.scatter_(1, channels, 1.0)
        z = torch.relu(u @ up.T).square()
        update = (z * mask[:, None, :]) @ down.T
    body = x[:, :-1] + update
    h3 = torch.cat((body, net.layer(x[:, -1:], 3)), dim=1)
    h4 = net.layer(h3, 4)
    return h3, h4, _unit(h4[:, -1])


def _maximum(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("Nonfinite state or score")
    return float(x.abs().max())


def _changed(x, y):
    return int(((x - y).abs().amax(dim=-1) > TOL).sum())


def _same(a, b):
    return all(
        torch.equal(x.contiguous().view(torch.int64), y.contiguous().view(torch.int64))
        for x, y in zip(a, b, strict=True)
    )


def _counts(y, plus, minus):
    correct = (plus > 0) == (y > 0)
    reversed_correct = (minus > 0) == (y < 0)
    return {
        "rows": len(y),
        "positiveTargets": int((y > 0).sum()),
        "flippedDecisions": int(((plus > 0) != (minus > 0)).sum()),
        "plusHits": int(correct.sum()),
        "minusHits": int(reversed_correct.sum()),
        "bothHits": int((correct & reversed_correct).sum()),
        "zeroScores": int((plus == 0).sum() + (minus == 0).sum()),
    }


@torch.inference_mode()
def evaluate(net, h, n):
    if h.dtype != torch.float64 or not 0 < n < len(h) or n % 2 or len(h) % 2:
        raise ValueError("Expected paired double hidden states")
    y = _target(h)
    banks = _choose(net, h[:n], y[:n])
    # Bank 0 is positive. Bank 1 is negative.
    layouts = [row.expand(len(h), -1) for row in banks]
    positive, negative = [_run(net, h, layout, True) for layout in layouts]
    design = torch.cat((positive[2][:n], negative[2][:n]))
    signed = torch.cat((y[:n], -y[:n]))
    w = torch.linalg.solve(
        (design.T @ design) / 2 + RIDGE * torch.eye(h.shape[-1], dtype=h.dtype),
        (design.T @ signed) / 2,
    )
    plus, minus = [result[2] @ w for result in (positive, negative)]
    error = {"layer3": 0.0, "layer4": 0.0, "score": 0.0}
    for result, layout, score in zip(
        (positive, negative), layouts, (plus, minus), strict=True
    ):
        dense = _run(net, h, layout, False)
        for j, key in enumerate(("layer3", "layer4")):
            error[key] = max(error[key], _maximum(result[j] - dense[j]))
        control = dense[2] @ w
        error["score"] = max(error["score"], _maximum(control - score))
        if not torch.equal(control > 0, score > 0):
            raise ArithmeticError("Dense decision disagreement")
    if max(error.values()) > TOL:
        raise ArithmeticError("Unmatched dense control")
    if not torch.equal(positive[0][:, -1], negative[0][:, -1]):
        raise ArithmeticError("Last token changed at layer 3")

    # Begin with positive banks, switch only the first evaluation row, undo
    # that change, and repeat it. No altered tensors enter the next pass.
    mixed = layouts[0].clone()
    mixed[n] = banks[1]

    def replay(layout):
        a, b, x = _run(net, h, layout, True)
        return a, b, x @ w

    initial = (positive[0], positive[1], plus)
    alternate = (negative[0], negative[1], minus)
    changed = replay(mixed)
    others = torch.arange(len(h)) != n
    checks = {
        "othersPreserved": _same(
            tuple(x[others] for x in initial), tuple(x[others] for x in changed)
        ),
        "selectedMatches": _same(
            tuple(x[n] for x in alternate), tuple(x[n] for x in changed)
        ),
        "withdrawn": _same(initial, replay(layouts[0])),
        "reapplied": _same(changed, replay(mixed)),
    }
    if not all(checks.values()):
        raise ArithmeticError("Mixed-batch replay mismatch")
    a, b = slice(n, None, 2), slice(n + 1, None, 2)
    data = {
        "train": _counts(y[:n], plus[:n], minus[:n]),
        "test": _counts(y[n:], plus[n:], minus[n:]),
        "testA": _counts(y[a], plus[a], minus[a]),
        "testB": _counts(y[b], plus[b], minus[b]),
        "changes": {
            "last3": _changed(positive[0][n:, -1], negative[0][n:, -1]),
            "last4": _changed(positive[1][n:, -1], negative[1][n:, -1]),
            "roleComparisons": len(h) - n,
            "roleSlot": 2
            * int((torch.arange(len(h))[a] != torch.arange(len(h))[b]).sum()),
            "roleRead": sum(
                _changed(path[2][a], path[2][b]) for path in (positive, negative)
            ),
            "roleScore": sum(
                int(((s[a] - s[b]).abs() > TOL).sum()) for s in (plus, minus)
            ),
            "roleDecision": sum(
                int(((s[a] > 0) != (s[b] > 0)).sum()) for s in (plus, minus)
            ),
        },
        "oneSided": int(bool((y[:n] == y[0]).all())),
        "trainRank": int((torch.linalg.svdvals(design) > RANK_TOL).sum()),
        "banks": banks.tolist(),
        "maxError": error,
        "checks": checks,
    }
    return data


def summarize(trials):
    rows = list(trials.values())
    total = {
        g: {k: sum(row[g][k] for row in rows) for k in rows[0][g]}
        for g in ("train", "test", "testA", "testB", "changes")
    }
    total.update(
        seeds=len(rows),
        oneSidedSeeds=sum(x["oneSided"] for x in rows),
        minTrainRank=min(x["trainRank"] for x in rows),
        maxTrainRank=max(x["trainRank"] for x in rows),
        maxError={k: max(x["maxError"][k] for x in rows) for k in rows[0]["maxError"]},
        checks={k: all(x["checks"][k] for x in rows) for k in rows[0]["checks"]},
    )
    return {
        "bySeed": trials,
        "total": total,
        "settings": {
            "decisionPositiveAbove": 0,
            "changeAbove": TOL,
            "denseTolerance": TOL,
            "trainRankSingularAbove": RANK_TOL,
            "ridge": RIDGE,
            "channelsPerBank": 4,
            "rankOrder": "signed mean descending, ties by ascending index; first four positive, last four negative",
        },
    }


@torch.inference_mode()
def report():
    trials = {}
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=64, length=12)
        net = Dory(cfg, w, recurrent)
        h = w["model.embed_tokens.weight"][ids]
        for layer in range(3):
            h = net.layer(h, layer)
        trials[str(seed)] = evaluate(net, h, 32)
    return summarize(trials)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
