"""SHAMA. Route two-token command pairs before the first Dory projection.

All models share one training-only calibration table. A test case is a tool,
not a pair member. No hidden source is returned with a test observation.
"""

import json
from copy import deepcopy
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture
from torch import nn
from torch.nn import functional as F

DT = torch.float64
TOL = 1e-9
SEEDS = range(4301101, 4301105)
TRAINED = ("write", "native", "linear", "neural", "output")
ACTIONS = (((0,), 1), ((1,), 1), ((0,), 3), ((1,), 3), ((0, 1), 3))
P = "model.layers.0.mixer."


class History(NamedTuple):
    mode: torch.Tensor
    old: torch.Tensor
    now: torch.Tensor
    response: torch.Tensor


class Sample(NamedTuple):
    x: torch.Tensor
    h: History
    target: torch.Tensor
    agree: torch.Tensor


def sample(seed, n, axis, *, train=False, transfer=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randint(8, shape, generator=rng)

    def signs(*shape):
        return (rand(*shape) < 4).long() * 2 - 1

    mode = rand(n) % 2
    degree = rand(n) % 2
    today = (degree + mode + int(transfer)) % 2

    def evidence(level, m):
        t = (1 + 2 * level) * signs(n)
        return (rand(n, m) < (4 + t[:, None])).long() * 2 - 1

    old = evidence(degree, 4)
    current = evidence(today, 3)
    source = signs(n)
    history = History(mode, old, current[:, :2].clone(), source * current[:, 2])
    a, b = signs(n), signs(n)
    bits = torch.stack((torch.stack((a, b), 1), torch.stack((-a, b), 1)), 1)
    noise = torch.randn(n, 1, 2, 8, generator=rng, dtype=DT)
    x = (noise + 1.35 * bits[..., None] * axis).flatten(0, 1)
    y = torch.where(source[:, None] > 0, bits[:, :, 1], bits[:, :, 0]) > 0
    data = Sample(x, history, y, bits[:, :, 0] == bits[:, :, 1])
    if train:
        return data, source
    return data


def features(h):
    cell = h.mode * 3 + h.old.sum(1).abs() // 2
    cue = h.now.sum(1).sign() * h.response
    return cell, cue


def calibrate(history, source):
    cell, cue = features(history)
    counted = cue != 0
    n = torch.bincount(cell[counted], minlength=6)
    k = torch.bincount(cell[counted & (source == cue)], minlength=6)
    return (2 * k - n).double() / (n + 2), n, k


def infer(h, coeff):
    cell, cue = features(h)
    return cue * coeff[cell]


def edit(h, mask=None):
    y = h.now.clone()
    if mask is None:
        y[:, 0] *= -1
    else:
        y[mask, 0] *= -1
    return h._replace(now=y)


def region(r):
    return r.sign().long() * (1 + (r.abs() >= 0.5).long()) + 2


def choose(logits, target, r):
    # Axes: actions, underlying cases, two answers.
    ok = ((logits > 0) == target).sum(2)
    table = torch.full((5,), 4, dtype=torch.long)
    for j in (0, 1, 3, 4):
        rows = region(r) == j
        if rows.any():
            table[j] = ok[:, rows].sum(1).argmax()
    return table, int(ok.sum(1).argmax())


def rows(groups, m):
    # Packed v,k vary by update, then group, then within-group coordinate.
    def ix(width, steps=1):
        return [
            j * width * 2 + i * width + d
            for j in range(steps)
            for i in groups
            for d in range(width)
        ]

    return {
        "v": ix(4, m),
        "k": ix(3, m),
        "q": ix(3),
        "a": ix(2),
        "b": ix(2, m),
        "z": ix(4),
    }


def accounting(action):
    groups, m = ACTIONS[action]
    n = len(groups)
    widths = {k: len(v) for k, v in rows(groups, m).items()}
    per_token = sum(widths.values())
    # Only z uses the last position alone. The packed q convolution needs both.
    dots = 2 * per_token - widths["z"]
    params = (
        8 * per_token
        + 4 * sum(widths[k] for k in "vkq")
        + 2 * widths["a"]
        + 9 * widths["z"]
    )
    return {
        "groupCount": n,
        "updates": m,
        "projectionRows": dots,
        "mixerWeights": params,
        "recurrentCells": n * 12,
        "directSquare": 2 * n * (2 * m) ** 2,
        "innovationCells": 2 * n * 2 * m * 2,
    }


def prefix(net, x, delta, action, backend):
    """Only gather the selected projection rows and output columns."""
    groups, m = ACTIONS[action]
    ix = rows(groups, m)
    b = len(x)
    h = len(groups)
    w = net.w
    u = net.norm(x) * w["model.layers.0.norm.weight"]
    if delta is not None:
        gain, shift = delta
        u = u * (1 + gain) + shift

    def proj(tag, last=False):
        return F.linear(u[:, -1] if last else u, w[P + tag + "_proj.weight"][ix[tag]])

    packed = torch.cat([proj(k) for k in "vkq"], dim=-1)
    cols = ix["v"] + [24 + i for i in ix["k"]] + [42 + i for i in ix["q"]]
    kernel = w[P + "conv1d.weight"][cols, 0]
    padded = F.pad(packed, (0, 0, kernel.shape[1] - 1, 0))
    mixed = F.silu((padded.unfold(1, kernel.shape[1], 1) * kernel).sum(-1))
    v, k, q = mixed.split([len(ix[t]) for t in "vkq"], dim=-1)
    g = -w[P + "A_log"][ix["a"]].exp() * F.softplus(
        proj("a") + w[P + "dt_bias"][ix["a"]]
    )
    beta = torch.sigmoid(proj("b"))
    out = backend(
        q.reshape(b, 2, h, 3),
        k.reshape(b, 2, m, h, 3),
        v.reshape(b, 2, m, 2 * h, 2),
        g,
        beta.reshape(b, 2, m, 2 * h),
    )
    gated = out[:, -1].flatten(1) * F.silu(proj("z", True))
    hidden = net.norm(gated.reshape(b, h, 4)).flatten(1) * w[P + "norm.weight"][ix["z"]]
    y = x[:, -1] + F.linear(hidden, w[P + "out_proj.weight"][:, ix["z"]])
    return net.layer(y[:, None], 1)[:, 0]


class Reader(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name

        def linear(a, b):
            return nn.Linear(a, b, dtype=DT)

        if name in ("native", "write", "output"):
            self.read = linear(8, 1)
        if name == "write":
            self.mod = nn.Parameter(torch.zeros(2, 2, 8, dtype=DT))
        if name in ("neural", "output"):
            self.direct = nn.Sequential(linear(33, 16), nn.Tanh(), linear(16, 1))
        if name == "linear":
            self.direct = linear(33, 1)

    def residual(self, net, x, r, action, backend):
        scale = r.repeat_interleave(2)[None, :, None, None]
        change = scale * torch.tanh(self.mod)[:, None]
        return prefix(net, x, change, action, backend)

    def forward(self, net, x, r, native):
        if self.name == "write":
            return torch.stack(
                [
                    self.read(self.residual(net, x, r, j, recurrent)).reshape(-1, 2)
                    for j in range(5)
                ]
            )
        if self.name == "native":
            return self.read(native).reshape(-1, 2)
        flat = x.flatten(1)
        cue = r.repeat_interleave(2)[:, None]
        value = self.direct(torch.cat((flat, cue, flat * cue), 1))
        if self.name == "output":
            value = value + self.read(native)
        return value.reshape(-1, 2)


def clean(net, x):
    return net.layer(net.layer(x, 0), 1)[:, -1]


def fit(seed, net, coeff, train, select):
    def stage(data):
        return net, data.x, infer(data.h, coeff), clean(net, data.x)

    train_args = stage(train)
    select_args = stage(select)
    held_r = select_args[2]
    models, log = {}, {}
    route = fixed = None
    for name in TRAINED:
        torch.manual_seed(seed)
        model = Reader(name)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03, foreach=False)
        best = -1
        for step in range(1, 61):
            optimizer.zero_grad()
            logits = model(*train_args)
            loss = F.binary_cross_entropy_with_logits(
                logits, train.target.double().expand_as(logits)
            )
            loss.backward()
            optimizer.step()
            if step % 10 == 0:
                with torch.no_grad():
                    logits = model(*select_args)
                    if name == "write":
                        table, one = choose(logits, select.target, held_r)
                        logits = logits[
                            table[region(held_r)], torch.arange(len(held_r))
                        ]
                    hits = int(((logits > 0) == select.target).sum())
                    if hits > best:
                        best = hits
                        models[name] = deepcopy(model).eval()
                        log[name] = {
                            "step": step,
                            "hits": hits,
                            "params": sum(p.numel() for p in model.parameters()),
                        }
                        if name == "write":
                            route, fixed = table, one
    return models, log, route, fixed


class Result(NamedTuple):
    scores: torch.Tensor
    hidden: torch.Tensor
    state: torch.Tensor
    action: torch.Tensor


def evaluate(net, model, x, r, path, triangular=False):
    # Instrument only. Padded audit copies do not represent a measured allocation.
    hidden = x.new_zeros(len(x), 8)
    padded = None if triangular else x.new_zeros(len(x), 4, 3, 2)
    repeated = path.repeat_interleave(2)
    if not ((path >= 0) & (path < 5)).all():
        raise ValueError("action")
    for action in range(5):
        mask = repeated == action
        if not mask.any():
            continue
        state = []

        def capture(q, k, v, g, beta, state=state):
            # Use the reference recurrence for the final token and capture its terminal state.
            from rtm_repair_memodaydory_model import unit

            b, t, m, n, f = v.shape
            keys = unit(k).repeat_interleave(n // q.shape[2], dim=-2)
            s = x.new_zeros(b, n, k.shape[-1], f)
            outputs = []
            qs = unit(q).repeat_interleave(n // q.shape[2], dim=-2)
            for i in range(t):
                s = s * g[:, i].exp()[..., None, None]
                for j in range(m):
                    u = keys[:, i, j, ..., None]
                    step = beta[:, i, j, :, None] * (v[:, i, j] - (s * u).sum(-2))
                    s = s + u * step.unsqueeze(-2)
                outputs.append((s * qs[:, i, ..., None]).sum(-2) / (3**0.5))
            state.append(s)
            return torch.stack(outputs, 1)

        hidden[mask] = model.residual(
            net, x[mask], r[path == action], action, parallel if triangular else capture
        )
        if not triangular:
            groups = ACTIONS[action][0]
            start = 2 * groups[0]
            padded[mask, start : start + 2 * len(groups)] = state[0]
    scores = model.read(hidden).reshape(-1, 2)
    if not torch.isfinite(scores).all():
        raise ArithmeticError("non-finite score")
    return Result(scores, hidden, padded, path)


def match(left, right, mask, tol=0):
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        chosen = mask.repeat_interleave(2) if i in (1, 2) else mask
        if i == 0 and not torch.equal(a[chosen] > 0, b[chosen] > 0):
            return False
        if i == 3 and not torch.equal(a[chosen], b[chosen]):
            return False
        if i != 3 and not torch.allclose(a[chosen], b[chosen], rtol=0, atol=tol):
            return False
    return True


def peak(a, b):
    value = (a - b).abs().max()
    if not torch.isfinite(value):
        raise ArithmeticError("non-finite difference")
    return value.item()


def compare(left, right, mask):
    a, b = left[mask], right[mask]
    return {
        "fixed": int((a & ~b).sum()),
        "lost": int((b & ~a).sum()),
        "net": int(a.sum() - b.sum()),
    }


def tally(paths):
    return torch.bincount(paths, minlength=5).tolist()


@torch.no_grad()
def audit(net, model, x, h, coeff, route, y, true):
    n = len(y)
    allrows = torch.ones(n, dtype=torch.bool)

    def infer_new(history):
        r = infer(history, coeff)
        path = route[region(r)]
        return evaluate(net, model, x, r, path)

    r = infer(h, coeff)
    corrupt = edit(h)
    wrong_r = infer(corrupt, coeff)
    wrong = infer_new(corrupt)
    restored = infer_new(edit(corrupt))
    again = infer_new(edit(edit(corrupt)))
    direct = evaluate(
        net, deepcopy(model), x, infer(corrupt, coeff), route[region(wrong_r)], True
    )
    checks = {
        "undo": match(restored, true, allrows),
        "reapply": match(again, wrong, allrows),
        "unrelated": True,
        "editedDirect": torch.equal(direct.scores > 0, wrong.scores > 0)
        and max(peak(direct.scores, wrong.scores), peak(direct.hidden, wrong.hidden))
        <= TOL,
    }
    for parity in (0, 1):
        mask = torch.arange(n) % 2 == parity
        partial = infer_new(edit(h, mask))
        checks["unrelated"] &= match(partial, wrong, mask, TOL) and match(
            partial, true, ~mask, TOL
        )
    zero = torch.zeros_like(r)

    def correct(v):
        return (v.scores > 0) == y

    def diff(a, b):
        return compare(correct(a), correct(b), allrows)

    cross = {"own": diff(true, wrong)}
    for k, path in (("true", true.action), ("wrong", wrong.action)):
        fixed = evaluate(net, model, x, r, path)
        flipped = evaluate(net, model, x, wrong_r, path)
        no_write = evaluate(net, model, x, zero, path)
        cross[k + "PathCorrection"] = diff(fixed, flipped)
        cross[k + "PathWriteTrue"] = diff(fixed, no_write)
        cross[k + "PathWriteWrong"] = diff(flipped, no_write)
    cross["noWriteRouteChange"] = diff(
        evaluate(net, model, x, zero, true.action),
        evaluate(net, model, x, zero, wrong.action),
    )
    cross["pathChanges"] = int((true.action != wrong.action).sum())
    cross["stateChangedRows"] = int(
        ((true.state - wrong.state).abs() > TOL).flatten(1).any(1).sum()
    )
    return checks, cross


def train_one(seed):
    cfg, w, _ = fixture(seed, rows=2, length=2)
    net = Dory(cfg, w, backend=recurrent)
    axis = torch.randn(8, generator=torch.Generator().manual_seed(seed + 100), dtype=DT)
    axis = axis / axis.norm()
    train, source = sample(seed + 200, 1024, axis, train=True)
    select = sample(seed + 300, 256, axis)
    coeff, n, k = calibrate(train.h, source)
    models, log, route, fixed = fit(seed + 600, net, coeff, train, select)
    fit_log = {
        "seed": seed,
        "route": route.tolist(),
        "fixed": fixed,
        "coeff": coeff.tolist(),
        "n": n.tolist(),
        "k": k.tolist(),
        "training": log,
    }
    return net, axis, models, coeff, route, fixed, fit_log


@torch.no_grad()
def test_one(job, transfer):
    net, axis, models, coeff, route, fixed, fit_log = job
    seed = fit_log["seed"]
    data = sample(seed + (500 if transfer else 400), 512, axis, transfer=transfer)
    x, h, y, agree = data
    r = infer(h, coeff)
    path = route[region(r)]
    model = models["write"]
    own = evaluate(net, model, x, r, path)
    direct_r = infer(h, coeff.clone())
    tri = evaluate(
        net, deepcopy(model), x, direct_r, route.clone()[region(direct_r)], True
    )
    native = clean(net, x)
    raw = prefix(net, x, None, 4, recurrent)
    diffs = {
        "hidden": peak(own.hidden, tri.hidden),
        "scores": peak(own.scores, tri.scores),
        "full": peak(native, raw),
    }
    checks, cross = audit(net, model, x, h, coeff, route, y, own)
    checks["numerical"] = max(diffs.values()) <= TOL
    checks["sameAnswers"] = torch.equal(own.scores > 0, tri.scores > 0)
    variants = {
        "removed": (torch.zeros_like(r), path),
        "opposite": (-r, path),
        "otherRoute": (r, route[region(-r)]),
        "full": (r, torch.full_like(path, 4)),
        "fixed": (r, torch.full_like(path, fixed)),
    }
    scores = {"write": own.scores, "direct": tri.scores}
    for tag, (signal, action) in variants.items():
        scores[tag] = evaluate(net, model, x, signal, action).scores
    for name in TRAINED[1:]:
        scores[name] = models[name](net, x, r, native)
    if not all(v.shape == y.shape and torch.isfinite(v).all() for v in scores.values()):
        raise ArithmeticError("bad comparison")
    masks = {"all": torch.ones_like(y), "agree": agree, "oppose": ~agree}
    for tag, test in (
        ("zero", r == 0),
        ("weak", (r != 0) & (r.abs() < 0.5)),
        ("strong", r.abs() >= 0.5),
        ("mode0", h.mode == 0),
        ("mode1", h.mode == 1),
    ):
        masks[tag] = test[:, None].expand_as(y)
    hits = {k: (v > 0) == y for k, v in scores.items()}
    arms = {}
    for k, v in hits.items():
        gap = hits["write"].int().sum(1) - v.int().sum(1)
        arms[k] = {
            "hits": int(v.sum()),
            "pairs": int(v.all(1).sum()),
            "maxCase": int(gap.max()),
            "contrasts": {
                label: compare(hits["write"], v, mask) for label, mask in masks.items()
            },
        }
    return {
        "seed": seed,
        "arms": arms,
        "checks": checks,
        "errors": diffs,
        "edit": cross,
        "sizes": {k: int(v.sum()) for k, v in masks.items()},
        "counts": tally(path),
        "counterRoutes": {k: tally(a) for k, (_, a) in variants.items()},
    }


def combine(rows):
    if isinstance(rows[0], dict):
        return {key: combine([r[key] for r in rows]) for key in rows[0]}
    if isinstance(rows[0], list):
        return [sum(c) for c in zip(*rows, strict=True)]
    return sum(rows)


def summarize(rows):
    arms = {}
    checks = {k: all(r["checks"][k] for r in rows) for k in rows[0]["checks"]}
    for name in rows[0]["arms"]:
        v = [r["arms"][name] for r in rows]
        d = combine(v)
        net = d["contrasts"]["all"]["net"]
        if net != sum(r["arms"]["write"]["hits"] for r in rows) - d["hits"]:
            raise ArithmeticError("bad contrast")
        del d["maxCase"]
        d["leaveCaseMin"] = net - max(a["maxCase"] for a in v)
        d["leaveSeedMin"] = net - max(a["contrasts"]["all"]["net"] for a in v)
        arms[name] = d
    counts = combine([r["counts"] for r in rows])
    costs = [accounting(k) for k in range(5)]
    budget = {
        k: 2 * sum(t[k] * c for t, c in zip(costs, counts, strict=True))
        for k in costs[0]
    }
    wins = [k for k, v in arms.items() if v["contrasts"]["all"]["net"] > 0]
    return {
        "arms": arms,
        "checks": checks,
        "verified": all(checks.values()),
        "wins": wins,
        "gate": all(checks.values())
        and len(wins) == len(arms) - 1
        and all(
            v["leaveCaseMin"] > 0
            and v["leaveSeedMin"] > 0
            and v["pairs"] < arms["write"]["pairs"]
            for k, v in arms.items()
            if k != "write"
        ),
        "counts": counts,
        "bothMembersCost": budget,
        "maxError": max(max(r["errors"].values()) for r in rows),
        "sizes": combine([r["sizes"] for r in rows]),
        "edit": combine([r["edit"] for r in rows]),
    }


def study():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs = [train_one(seed) for seed in SEEDS]
    rows = {
        k: [test_one(job, k == "transfer") for job in jobs]
        for k in ("same", "transfer")
    }
    return {
        "fits": [job[-1] for job in jobs],
        "byAction": [accounting(i) for i in range(5)],
        "rows": rows,
        "summary": {k: summarize(v) for k, v in rows.items()},
        "note": "A triangular identity is a structural tie. Disagreement is an audit failure, never a pass. Cases share two queries. Counts are cases, and sizes are answers. Projection rows count q,k,v,a,b,z over both tokens, excluding the out projection, MLP and routing. Mixer weights are touched elements per query, excluding input norm. BothMembersCost sums per-answer sizes, not resident weights, time, live allocation or RSS. State capture pads absent groups only for revision audits. Changes in edit compare verified with corrupted histories.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
