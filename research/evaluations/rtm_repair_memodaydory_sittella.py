"""SITTELLA. Conditional one-command certificate and one-axis residual write.

Only a certificate for the sign of a *particular score*. The hidden source,
command truth and generative semantic direction are unavailable to the fits.
"""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_shama as s
import torch

SEEDS = range(4301301, 4301305)
SCALES = (1, 2, 4)


class Scores(NamedTuple):
    first_b: torch.Tensor
    stop: torch.Tensor
    # Unread command entries are masked by a zero. Only use both on the tail.
    raw: torch.Tensor
    value: torch.Tensor
    r: torch.Tensor


class Fit(NamedTuple):
    net: s.Dory
    axis: torch.Tensor
    coeff: torch.Tensor
    pooled: torch.Tensor
    scale: int
    action: int
    beta: torch.Tensor
    native: torch.Tensor
    output: torch.Tensor
    log: dict


class Result(NamedTuple):
    stop: torch.Tensor
    value: torch.Tensor
    adapted: torch.Tensor
    hidden: torch.Tensor
    scores: torch.Tensor


def mixture(raw, r, limit=True):
    vals = (1.35 * raw).tanh() if limit else raw
    return ((1 - r) * vals[:, 0] + (1 + r) * vals[:, 1]) / 2


def read(x, axis, r, *, skip=True):
    # Each pair is scored as two unrelated queries. No reuse of a sibling's answer.
    r = r.repeat_interleave(2)
    first = (r > 0).long()
    idx = torch.arange(len(x))
    one = (x[idx, first] * axis).sum(-1)
    dominant = (1 + r.abs()) / 2
    amt = dominant * (1.35 * one).tanh()
    stop = (
        amt.abs() > 1 - dominant if skip else torch.zeros_like(first, dtype=torch.bool)
    )
    raw = x.new_zeros(len(x), 2)
    raw[idx, first] = one
    take = idx[~stop]
    raw[take, 1 - first[take]] = (x[take, 1 - first[take]] * axis).sum(-1)
    value = mixture(raw, r)
    return Scores(first, stop, raw, value, r)


def augment(z):
    return torch.cat((z, z.new_ones(len(z), 1)), 1)


def ridge(h, y):
    u = augment(h)
    return torch.linalg.solve(u.T @ u + torch.eye(u.shape[1], dtype=u.dtype), u.T @ y)


def semantic_axis(data):
    signed = 2 * data.target.double().flatten() - 1
    m = (signed[:, None] * data.x.sum(1)).mean(0)
    if not m.norm() > 0:
        raise ValueError("degenerate training orientation")
    return m / m.norm()


def insert(x, axis, raw_b, z, scale):
    out = x.clone()
    out[:, 1] += (scale * z - raw_b)[:, None] * axis
    return out


def tail(sample, axis, coeff):
    cue = s.infer(sample.h, coeff)
    fields = read(sample.x, axis, cue)
    mask = ~fields.stop
    return (
        sample.x[mask],
        fields.raw[mask, 1],
        fields.value[mask],
        sample.target.flatten()[mask],
    )


def corrected_features(hidden, score):
    return torch.cat((hidden, score[:, None]), dim=1)


def fit(net, train, source, select):
    axis = semantic_axis(train)
    coeff, n, k = s.calibrate(train.h, source)
    pooled = (2 * k.sum() - n.sum()).double() / (n.sum() + 2)
    x, b, z, y = tail(train, axis, coeff)
    vx, vb, vz, vy = tail(select, axis, coeff)
    target = 2 * y.double() - 1
    clean = s.clean(net, x)
    native = ridge(clean, target)
    output = ridge(corrected_features(clean, z), target)
    options = []
    for scale, action in product(SCALES, range(5)):
        h = s.prefix(net, insert(x, axis, b, z, scale), None, action, s.recurrent)
        beta = ridge(h, target)
        pred = (
            augment(
                s.prefix(
                    net, insert(vx, axis, vb, vz, scale), None, action, s.recurrent
                )
            )
            @ beta
        )
        hits = int(((pred > 0) == vy).sum())
        order = (-hits, s.accounting(action)["projectionRows"], scale, action)
        options.append((order, beta))
    (neg, _, scale, action), beta = min(options, key=lambda p: p[0])
    log = {
        "trainTail": len(x),
        "selectTail": len(vx),
        "tailHits": -neg,
        "action": action,
        "scale": scale,
        "pooled": float(pooled),
        "coeff": coeff.tolist(),
    }
    return Fit(net, axis, coeff, pooled, scale, action, beta, native, output, log)


def run(f, x, fields, kind="write"):
    stop, raw, z, r = fields.stop, fields.raw, fields.value, fields.r
    out = z.clone()
    hidden = x.new_zeros(len(x), 8)
    adapted = x.new_zeros(len(x), 8)
    m = ~stop
    if m.any():
        u = x[m]
        evidence = z[m]
        beta = f.beta
        if kind in ("native", "output"):
            h = s.clean(f.net, u)
            beta = f.native if kind == "native" else f.output
        else:
            if kind == "reverse":
                evidence = mixture(raw[m], -r[m])
            elif kind == "zero":
                evidence = mixture(raw[m], torch.zeros_like(r[m]))
            if kind != "removed":
                u = insert(u, f.axis, raw[m, 1], evidence, f.scale)
            h = s.prefix(
                f.net,
                u,
                None,
                f.action,
                s.parallel if kind == "triangle" else s.recurrent,
            )
        hidden[m] = h
        adapted[m] = u[:, 1]
        out[m] = (
            augment(corrected_features(h, evidence) if kind == "output" else h) @ beta
        )
    if not torch.isfinite(out).all():
        raise ArithmeticError("non-finite")
    return Result(stop, z, adapted, hidden, out)


def check(a, b, mask=None):
    if mask is None:
        mask = torch.ones_like(a.stop)
    return (
        torch.equal(a.stop[mask], b.stop[mask])
        and torch.equal(a.scores[mask] > 0, b.scores[mask] > 0)
        and all(
            torch.allclose(x[mask], y[mask], atol=s.TOL, rtol=0)
            for x, y in zip(a[1:], b[1:], strict=True)
        )
    )


def audit(f, x, h, truth, own):
    def one(history, kind="write"):
        return run(f, x, read(x, f.axis, s.infer(history, f.coeff)), kind)

    wrong = s.edit(h)
    error = one(wrong)
    again = one(s.edit(s.edit(wrong)))
    original = one(s.edit(wrong))
    flags = {
        "undo": check(original, own),
        "reapply": check(again, error),
        "unrelated": True,
        "wrongDirect": check(one(wrong, "triangle"), error),
    }
    for parity in (0, 1):
        m = torch.arange(len(h.mode)) % 2 == parity
        partial = one(s.edit(h, m))
        row = m.repeat_interleave(2)
        flags["unrelated"] &= check(partial, error, row) and check(partial, own, ~row)
    fixed = (own.scores > 0) == truth
    initial = (error.scores > 0) == truth
    changes = {
        "changedStop": int((own.stop != error.stop).sum()),
        "residual": int(((own.adapted - error.adapted).abs().amax(1) > s.TOL).sum()),
        "hidden": int(((own.hidden - error.hidden).abs().amax(1) > s.TOL).sum()),
        "scoreChanged": int(((own.value - error.value).abs() > s.TOL).sum()),
        **s.compare(fixed, initial, torch.ones_like(truth)),
    }
    return flags, changes


def train_one(seed):
    cfg, w, _ = s.fixture(seed, rows=2, length=2)
    net = s.Dory(cfg, w, s.recurrent)
    true_axis = torch.randn(
        8, generator=torch.Generator().manual_seed(seed + 100), dtype=s.DT
    )
    true_axis = true_axis / true_axis.norm()
    train, source = s.sample(seed + 200, 1536, true_axis, train=True)
    select = s.sample(seed + 300, 384, true_axis)
    return seed, true_axis, fit(net, train, source, select)


def count(f, fields):
    n = len(fields.stop)
    stopped = int(fields.stop.sum())
    cost = s.accounting(f.action)
    return {
        "answers": n,
        "stopped": stopped,
        "needed": 2 * n - stopped,
        "allDirections": 2 * n,
        "rows": (n - stopped) * cost["projectionRows"],
        "fullRows": n * cost["projectionRows"],
        "alwaysBothGroups": n * s.accounting(4)["projectionRows"],
        "tailBothGroups": (n - stopped) * s.accounting(4)["projectionRows"],
    }


def test_one(job, transfer):
    seed, true_axis, f = job
    x, h, y, agree = s.sample(
        seed + (500 if transfer else 400), 512, true_axis, transfer=transfer
    )
    r = s.infer(h, f.coeff)
    fields = read(x, f.axis, r)
    own = run(f, x, fields)
    tri = run(f, x, read(x, f.axis, s.infer(h, f.coeff)), "triangle")
    flags, changes = audit(f, x, h, y.flatten(), own)
    flags["same"] = check(own, tri)
    flags["triangleAnswer"] = torch.equal(own.scores > 0, tri.scores > 0)
    full = read(x, f.axis, r, skip=False)
    flags["certificate"] = torch.equal(fields.value > 0, full.value > 0)
    flags["preference"] = bool(((fields.first_b == 1) == (fields.r > 0)).all())
    raw, t = full.raw, full.r
    scores = {
        "write": own.scores,
        "triangle": tri.scores,
        "always": run(f, x, full).scores,
        "saturated": full.value,
        "linear": mixture(raw, t, False),
        "top": raw[torch.arange(len(x)), fields.first_b],
        "pooled": mixture(raw, (s.features(h)[1] * f.pooled).repeat_interleave(2)),
        "directZero": mixture(raw, torch.zeros_like(t)),
        "directReverse": mixture(raw, -t),
    }
    for kind in ("reverse", "removed", "zero", "native", "output"):
        scores[kind] = run(f, x, fields, kind).scores
    hits = {k: (v.reshape(-1, 2) > 0) == y for k, v in scores.items()}
    masks = {
        "all": torch.ones_like(y),
        "agree": agree,
        "oppose": ~agree,
        "stop": own.stop.reshape(-1, 2),
        "tail": ~own.stop.reshape(-1, 2),
    }
    for j in (0, 1):
        masks[f"mode{j}"] = (h.mode == j)[:, None].expand_as(y)
    arms = {}
    for k, v in hits.items():
        gap = hits["write"].int().sum(1) - v.int().sum(1)
        arms[k] = {
            "hits": int(v.sum()),
            "pairs": int(v.all(1).sum()),
            "maxCase": int(gap.max()),
            "contrasts": {
                label: s.compare(hits["write"], v, mask)
                for label, mask in masks.items()
            },
        }
    return {
        "seed": seed,
        "arms": arms,
        "checks": flags,
        "cost": count(f, fields),
        "sizes": {k: int(m.sum()) for k, m in masks.items()},
        "edit": changes,
        "maxError": max(s.peak(own.hidden, tri.hidden), s.peak(own.scores, tri.scores)),
    }


def summarize(rows):
    checks = {k: all(r["checks"][k] for r in rows) for k in rows[0]["checks"]}
    arms = {}
    for name in rows[0]["arms"]:
        vs = [r["arms"][name] for r in rows]
        item = s.combine(vs)
        del item["maxCase"]
        net = item["contrasts"]["all"]["net"]
        if net != sum(r["arms"]["write"]["hits"] for r in rows) - item["hits"]:
            raise ArithmeticError("mismatched contrasts")
        item["leaveCaseMin"] = net - max(v["maxCase"] for v in vs)
        item["leaveSeedMin"] = net - max(v["contrasts"]["all"]["net"] for v in vs)
        arms[name] = item
    wins = [k for k, v in arms.items() if v["contrasts"]["all"]["net"] > 0]
    gate = (
        all(checks.values())
        and len(wins) == len(arms) - 1
        and all(
            arms[k]["leaveCaseMin"] > 0
            and arms[k]["leaveSeedMin"] > 0
            and arms[k]["pairs"] < arms["write"]["pairs"]
            for k in wins
        )
    )
    return {
        "checks": checks,
        "maxError": max(r["maxError"] for r in rows),
        "wins": wins,
        "gate": gate,
        "arms": arms,
        **{key: s.combine([r[key] for r in rows]) for key in ("cost", "edit", "sizes")},
    }


@torch.no_grad()
def study():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs = [train_one(seed) for seed in SEEDS]
    rows = {
        k: [test_one(job, k == "transfer") for job in jobs]
        for k in ("same", "transfer")
    }
    return {
        "fits": [{"seed": seed, **f.log} for seed, _, f in jobs],
        "summary": {k: summarize(v) for k, v in rows.items()},
        "rows": rows,
        "note": "Opposite and zero hold stops fixed unless named direct. Scores compare write to each control. Edit compares true versus flipped first current sign. ScoreChanged compares the partial weighted score on early exits, not an unread command. Residual and hidden slots on early exits are zero padding only. Needed counts command inner products, excluding ridge, projection rows, direct verification and separate controls. Output control computes its own full unmodified tail. No RSS or timing claim.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
