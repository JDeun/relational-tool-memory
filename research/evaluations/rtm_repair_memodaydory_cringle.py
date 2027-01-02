"""CRINGLE. Two role keys and physically separate values on a toy prefix."""

import json
from collections import Counter

import rtm_repair_memodaydory_bridle as br
import rtm_repair_memodaydory_gaff_ops as op
import torch
from rtm_repair_memodaydory_halyard import grade, identify
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture
from torch.nn import functional as F

SEEDS = range(997301, 997309)
TOOLS = 32
STYLES = 4
ROWS = TOOLS * STYLES * 4
TOL = 1e-9


def scene(seed, phase):
    rng = torch.Generator().manual_seed(2 * seed + phase)

    def noise(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    n = TOOLS * STYLES
    bg = 0.2 * noise(TOOLS, 1, 4, 2, 8) + 0.22 * noise(TOOLS, STYLES, 4, 2, 8)
    bg = bg.reshape(n, 4, 2, 8)
    bg[:, 0, 0, 0] += 1.6
    bg[:, 1, 0, 1] += 1.6
    values = bg.new_tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    tokens = bg[:, None].expand(-1, 4, -1, -1, -1).clone()
    tokens[:, :, :2, 1, 2] += values
    shuffle = noise(n, 4).argsort(1)
    tokens = tokens.gather(2, shuffle[:, None, :, None, None].expand_as(tokens))
    modes = (noise(TOOLS) > 0).long()
    role = torch.stack((modes, 1 - modes), dim=1)
    labels = values.repeat(n, 1).gather(1, role.repeat_interleave(STYLES * 4, dim=0))
    estimates = torch.tensor(
        [
            [identify((br.A, br.B)[r], i % 2) for r in group]
            for i, group in enumerate(role.tolist())
        ]
    )
    return (
        tokens.reshape(ROWS, 8, 8),
        estimates.repeat_interleave(STYLES * 4, dim=0),
        labels,
    )


def keys(x):
    z = op.unit(x)
    lag = F.pad(z[:, :-1], (0, 0, 1, 0))
    return torch.cat((lag, z), dim=-1)


def locations(scores):
    """Maximize the two key scores, excluding a collision. First winning pair."""
    n, slots, roles = scores.shape
    if slots < 2 or roles != 2:
        raise ValueError("Need two distinguishable locations")
    both = scores[:, :, 0, None] + scores[:, None, :, 1]
    both.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    j = both.view(n, -1).argmax(-1)
    return torch.stack((j // slots, j % slots), dim=1)


def train(x, r, y):
    k = keys(x)
    q = x.new_zeros((k.shape[-1], 2), requires_grad=True)
    v = x.new_zeros(x.size(-1), requires_grad=True)
    opt = torch.optim.Adam((q, v), lr=0.1)
    for _ in range(80):
        opt.zero_grad()
        score = ((k @ q).softmax(1) * (x @ v)[:, :, None]).sum(1).gather(1, r)
        F.binary_cross_entropy_with_logits(score, (y + 1) / 2).backward()
        opt.step()
    return q.detach(), v.detach()


def pick(x, idx):
    return x[torch.arange(len(x))[:, None], idx]


def edit(x, idx, d, active):
    """Orthogonal exchange, with the unedited states preserved for rollback."""
    if (idx[:, 0] == idx[:, 1]).any():
        raise ValueError("Colliding positions")
    out = x.clone()
    rows = torch.where(active)[0]
    src = idx[rows, 0]
    dst = idx[rows, 1]
    delta = ((x[rows, dst] - x[rows, src]) @ d)[:, None] * d
    out[rows, src] += delta
    out[rows, dst] -= delta
    return out


def matrix(z):
    return z.flatten(0, 1)


def pair_read(x, idx, r):
    chosen = pick(x, idx)
    mean = x.mean(1)[:, None].expand_as(chosen)
    a = chosen.gather(1, r[..., None].expand_as(chosen))
    return a, mean


def suffix(net, x, idx):
    h = net.layer(net.layer(x, 1), 2)
    return torch.cat((pick(h, idx)[:, 0], h.mean(1)), dim=-1)


def check_equal(a, b):
    if not torch.equal(
        a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)
    ):
        raise ArithmeticError("Isolation or restoration failure")


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    control = Dory(cfg, w, parallel)
    xt, rt, yt = scene(seed, 0)
    xv, rv, yv = scene(seed, 1)
    x = net.layer(torch.cat((xt, xv)), 0)
    r = torch.cat((rt, rv))
    q, value = train(x[:ROWS], rt, yt)
    d = op.unit(value)
    keyscores = keys(x) @ q
    idx = locations(keyscores)
    a, m = pair_read(x, idx, r)
    b, _ = pair_read(x, idx, 1 - r)
    soft = (keyscores.softmax(1) * (x @ value)[:, :, None]).sum(1).gather(1, r)
    raw = x.repeat_interleave(2, dim=0)
    slots = idx.repeat_interleave(2, dim=0)
    active = r.flatten().bool()
    edited = edit(raw, slots, d, active)
    # Closed form of the post-write A vector and mean without changing a token.
    pair = pick(x, idx)
    new_a = pair[:, 0, None] + ((a - pair[:, 0, None]) @ d)[..., None] * d
    calc = torch.cat((new_a, m), dim=-1)
    literal = torch.cat((pick(edited, slots)[:, 0], edited.mean(1)), dim=-1)
    gap = float((matrix(calc) - literal).abs().max())
    n = 2 * ROWS

    def linear(z):
        u = op.unit(z)
        return u[n:] @ op.ridge(u[:n], yt.flatten())

    h = suffix(net, edited, slots)
    head = op.ridge(op.unit(h[:n]), yt.flatten())
    native = op.unit(h[n:]) @ head
    triangular = op.unit(suffix(control, edited[n:], slots[n:])) @ head
    gap = max(gap, float((native - triangular).abs().max()))
    if gap > TOL or not torch.equal(native > 0, triangular > 0):
        raise ArithmeticError("Unexpected expansion mismatch")
    post = net.layer(net.layer(x, 1), 2)
    after, avg = pair_read(post, idx, r)

    def read(state):
        return op.unit(suffix(net, state, slots[n:])) @ head

    opposite = edit(raw[n:], slots[n:], d, ~active[n:])
    scores = {
        "internal": native,
        "soft": soft[ROWS:].flatten(),
        "chosen": linear(matrix(torch.cat((a, m), -1))),
        "expanded": linear(matrix(calc)),
        "removed": read(raw[n:]),
        "opposite": read(opposite),
        "post": linear(matrix(torch.cat((after, avg), -1))),
        "product": linear(matrix(torch.cat((a, b, a * b, m), -1))),
        "triangle": triangular,
    }

    def by_tool(s):
        return ((s > 0) == (yv.flatten() > 0)).reshape(TOOLS, -1).sum(1)

    metrics = {}
    for name, s in scores.items():
        block = grade(s.reshape(ROWS, 2), yv)
        gain = by_tool(native) - by_tool(s)
        block["leaveMin"] = int(gain.sum() - gain.max())
        metrics[name] = block
    mask = torch.zeros_like(active[n:])
    mask[: STYLES * 4 * 2 : 2] = True

    def replay(revised):
        role = active[n:] ^ (mask & revised)
        u = edit(raw[n:], slots[n:], d, role)
        return u, read(u)

    old = (edited[n:], native)
    change, undo, redo = replay(True), replay(False), replay(True)
    for p, v, back, twice in zip(old, change, undo, redo, strict=True):
        check_equal(p[~mask], v[~mask])
        check_equal(p, back)
        check_equal(v, twice)
    move = (native > 0) != (change[1] > 0)
    need = (yv[:, 0] != yv[:, 1]).repeat_interleave(2)
    audit = {
        "editRows": int(mask.sum()),
        "required": int((mask & need).sum()),
        "requiredMove": int((move & need & mask).sum()),
        "unwantedMove": int((move & ~need & mask).sum()),
    }
    return metrics, audit, gap


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    totals = {}
    edits = Counter()
    detail = {}
    passed = Counter()
    maxdiff = 0.0
    for seed in SEEDS:
        metrics, edit_counts, error = trial(seed)
        detail[str(seed)] = {"metrics": metrics, "edits": edit_counts}
        edits.update(edit_counts)
        maxdiff = max(maxdiff, error)

        def wins(key, m=metrics):
            return m[key]["leaveMin"] > 0 and m["internal"]["pairs"] > m[key]["pairs"]

        passed["main"] += all(
            wins(k) for k in ("chosen", "post", "expanded", "product", "soft")
        )
        passed["beatsRemoved"] += wins("removed")
        for name, summary in metrics.items():
            totals.setdefault(name, Counter()).update(
                {k: v for k, v in summary.items() if k != "leaveMin"}
            )
    return {
        "aggregate": totals,
        "edits": edits,
        "passes": passed,
        "bySeed": detail,
        "maxError": maxdiff,
        "triangularEqual": True,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
