"""HALYARD: select tokens with an inferred relation before pooling in a toy net."""

import json
from collections import Counter

import rtm_repair_memodaydory_bridle as br
import rtm_repair_memodaydory_gaff_ops as op
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture
from torch.nn import functional as F

SEEDS = range(996301, 996309)
DTYPE = torch.float64
N_TOOLS = 32
N_STYLE = 4
ROWS = N_TOOLS * N_STYLE * 4
TOL = 1e-9


def identify(table, inverted):
    data = br.intervene(table, 0, 1, inverted, (0, 1, 2, 3))
    rel = br.infer(data, br.calibrate(inverted))
    if rel is None or rel.table not in (br.A, br.B) or rel.sign or not rel.tested:
        raise ValueError("Ambiguous role")
    return int(rel.table == br.B)


def inputs(seed, split):
    """No target, role or token index is concatenated to the features."""
    rng = torch.Generator().manual_seed(5 * seed + split)

    def noise(*shape):
        return torch.randn(*shape, dtype=DTYPE, generator=rng)

    count = N_TOOLS * N_STYLE
    common = 0.25 * noise(N_TOOLS, 1, 1, 8)
    scene = common + 0.25 * noise(N_TOOLS, N_STYLE, 8, 8)
    scene = scene.reshape(count, 8, 8)
    order = noise(count, 8).argsort(-1)
    # Roles share a value axis. Only the first two coordinates identify a role.
    scene[:, 0, 0] += 1.5
    scene[:, 1, 1] += 1.5
    states = scene[:, None].expand(-1, 4, -1, -1).clone()
    ab = states.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    states[:, :, :2, 2] += ab
    x = torch.gather(states, 2, order[:, None, :, None].expand_as(states))
    layout = (noise(N_TOOLS) > 0).long()
    truth = torch.stack((layout, 1 - layout), dim=1)
    ids = truth.repeat_interleave(4 * N_STYLE, dim=0)
    answers = ab.repeat(count, 1).gather(1, ids)
    inferred = torch.tensor(
        [
            [identify((br.A, br.B)[t], i % 2) for t in group]
            for i, group in enumerate(truth.tolist())
        ]
    )
    return x.flatten(0, 1), inferred.repeat_interleave(4 * N_STYLE, dim=0), answers


def select(x, role, query):
    keys = query[role]
    weights = (keys @ x.transpose(1, 2)).softmax(dim=-1)
    return weights @ x


def learn(x, role, target):
    query = torch.zeros((2, 8), dtype=DTYPE, requires_grad=True)
    read = torch.zeros(8, dtype=DTYPE, requires_grad=True)
    optimizer = torch.optim.Adam([query, read], lr=0.1)
    for _ in range(80):
        optimizer.zero_grad()
        value = select(x, role, query) @ read
        loss = F.binary_cross_entropy_with_logits(value, (target + 1) / 2)
        loss.backward()
        optimizer.step()
    return query.detach(), read.detach()


def write(x, role, q):
    chosen = select(x, role, q)
    avg = x.mean(1, keepdim=True).expand_as(chosen)
    return torch.stack((chosen, avg), dim=2)


def suffix(net, w):
    h = w.flatten(0, 1)
    return net.layer(net.layer(h, 1), 2).flatten(1)


def replay(x, role, q, read):
    # Change one mode of one tool. Regenerate writes, including unaffected rows.
    mask = torch.zeros_like(role, dtype=torch.bool)
    mask[: 4 * N_STYLE, 0] = True
    alt = role.clone()
    alt[mask] = 1 - alt[mask]

    def compute(r):
        z = write(x, r, q)
        s = read(z)
        return z, s

    a, b, c, d = map(compute, (role, alt, role, alt))
    for old, new, undo, again in zip(a, b, c, d, strict=True):
        for first, second in ((old, undo), (new, again), (old[~mask], new[~mask])):
            if not torch.equal(
                first.contiguous().view(torch.int64),
                second.contiguous().view(torch.int64),
            ):
                raise ArithmeticError("Intervention isolation or restoration failed")
    return {
        "writesMoved": int((a[0][mask] != b[0][mask]).flatten(1).any(1).sum()),
        "predictionsMoved": int(((a[1][mask] > 0) != (b[1][mask] > 0)).sum()),
    }


def grade(scores, target):
    if scores.shape != target.shape or not torch.isfinite(scores).all():
        raise ValueError("Invalid pair scores")
    correct = (scores > 0) == (target > 0)
    flip = (scores[:, 0] > 0) != (scores[:, 1] > 0)
    expected = target[:, 0] != target[:, 1]
    both = correct.all(1)
    return {
        "hits": int(correct.sum()),
        "pairs": int(both.sum()),
        "quartets": int(both.reshape(-1, 4).all(1).sum()),
        "flip": int((flip & expected).sum()),
        "hold": int((~flip & ~expected).sum()),
        "flipBoth": int((both & expected).sum()),
        "holdBoth": int((both & ~expected).sum()),
    }


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    dual = Dory(cfg, w, parallel)
    xt, rt, yt = inputs(seed, 0)
    xv, rv, yv = inputs(seed, 1)
    x = op.unit(net.layer(torch.cat((xt, xv)), 0))
    r = torch.cat((rt, rv))
    q, head = learn(x[:ROWS], rt, yt)
    z = write(x, r, q)
    n = ROWS * 2

    def project(h):
        u = op.unit(h)
        return op.ridge(u[:n], yt.flatten())

    def linear(h):
        return (op.unit(h[n:]) @ project(h)).reshape(-1, 2)

    h = suffix(net, z)
    a = project(h)

    def read(s):
        return (op.unit(suffix(net, s)) @ a).reshape(-1, 2)

    native = (op.unit(h[n:]) @ a).reshape(-1, 2)
    direct = (op.unit(suffix(dual, z))[n:] @ a).reshape(-1, 2)
    scores = {
        "internal": native,
        "mean": linear(z[:, :, 1].flatten(0, 1)),
        "trained": z[ROWS:, :, 0] @ head,
        "selected": linear(z[:, :, 0].flatten(0, 1)),
        "concat": linear(z.flatten(0, 1).flatten(1)),
        "opposite": read(write(x[ROWS:], 1 - rv, q)),
        "triangle": direct,
    }
    err = float((native - direct).abs().max())
    if err > TOL or not torch.equal(native > 0, direct > 0):
        raise ArithmeticError("Exact expansion mismatch")
    audit = replay(x[ROWS:], rv, q, read)
    if not torch.equal(native, read(write(x[ROWS:], rv, q))):
        raise ArithmeticError("Stored prediction mismatch")
    results = {k: grade(v, yv) for k, v in scores.items()}

    def per_tool(v):
        return ((v > 0) == (yv > 0)).reshape(N_TOOLS, -1).sum(-1)

    for name, value in scores.items():
        delta = per_tool(native) - per_tool(value)
        results[name]["leaveMin"] = int(delta.sum() - delta.max())
    return results, audit, err


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    by_seed = {}
    totals = {}
    edits = Counter()
    diff = 0.0

    def beats(arms, ctrl):
        a, b = arms["internal"], arms[ctrl]
        return a["hits"] > b["hits"] and a["pairs"] > b["pairs"] and b["leaveMin"] > 0

    for seed in SEEDS:
        result, changed, err = trial(seed)
        by_seed[str(seed)] = {"metrics": result, "modification": changed}
        edits.update(changed)
        diff = max(diff, err)
        for key, arm in result.items():
            totals.setdefault(key, Counter()).update(
                {k: v for k, v in arm.items() if k != "leaveMin"}
            )
    return {
        "bySeed": by_seed,
        "aggregate": totals,
        "mainSeeds": sum(
            all(beats(b["metrics"], c) for c in ("trained", "selected", "concat"))
            for b in by_seed.values()
        ),
        "beatsMeanSeeds": sum(beats(b["metrics"], "mean") for b in by_seed.values()),
        "unaffectedUndoRedo": True,
        "modification": edits,
        "maxScoreDifference": diff,
        "exactDecisions": True,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
