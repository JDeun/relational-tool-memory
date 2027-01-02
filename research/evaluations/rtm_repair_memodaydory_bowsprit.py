"""BOWSPRIT. Noisy paired-source interventions in a small network.

The simulator's labels enter fitting only on training tools. A validation
case uses its tokens and its own mode history. Mode and expression pairs
are reassembled for evaluation only.
"""

import json
from collections import Counter
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_bowsprit_heads as heads
import rtm_repair_memodaydory_bridle as br
import torch
from rtm_repair_memodaydory_gaff_ops import ridge, unit
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(1481101, 1481109)
DTYPE = torch.float64
TOL = 1e-9
TOOLS = 8
ROWS = 256
LEVELS = ("embedding", "l0", "l2", "l4")
METHODS = ("map", "marginal", "gated", "prior")
METRICS = ("hits", "pairs", "flipBoth", "holdBoth")


class Scene(NamedTuple):
    x: torch.Tensor
    tools: torch.Tensor
    events: tuple
    forced: torch.Tensor
    role: torch.Tensor
    correction: torch.Tensor
    order: torch.Tensor


def history(which, inverted):
    table = (br.A, br.B)[which]
    return br.intervene(table, 0, 1, inverted, (0, 1, 2, 3)), br.calibrate(inverted)


def infer(pair):
    rel = br.infer(*pair)
    if rel is None or not rel.tested or rel.table not in (br.A, br.B) or rel.sign:
        raise ValueError("Missing role evidence")
    return int(rel.table == br.B)


def roles(events, tools):
    assignments = torch.tensor([[infer(entry) for entry in row] for row in events])
    return assignments[tools]


def responses(a, b, edit):
    return [(v, -v, -1, 1)[edit] for v in (a, b)]


def scene(seed, split):
    rng = torch.Generator().manual_seed(3 * seed + split)

    def noise(*shape):
        return torch.randn(*shape, generator=rng, dtype=DTYPE)

    factors = list(product(range(TOOLS), (-1, 1), (-1, 1), range(4), range(2)))
    tools, a, b, edit, _ = torch.tensor(factors).T
    # Flip the physical sentence order once per expression pair. Neither
    # the index nor the orientation code is an input to any predictor.
    order = ((noise(ROWS // 2) > 0).long()[:, None] ^ torch.arange(2)).flatten()
    x = 0.18 * noise(TOOLS, 1, 8)[tools] + 0.20 * noise(ROWS, 8, 8)
    rows = torch.arange(ROWS)
    for role, value in enumerate((a, b)):
        start = 1 + 2 * (role ^ order)
        x[rows, start, role] += 1.6
        x[rows, start + 1, 2] += value
    x[rows, 5, 3] += 1.0
    x[rows, 6, 4 + edit] += 1.7
    orientation = (noise(TOOLS) > 0).long()
    local = torch.stack((orientation, 1 - orientation), 1)
    events = tuple(
        tuple(history(role, i % 2) for role in pair)
        for i, pair in enumerate(local.tolist())
    )
    forced = torch.tensor(
        [responses(u, v, e) for _, u, v, e, _ in factors], dtype=DTYPE
    )
    if not torch.equal(roles(events, tools), local[tools]):
        raise ArithmeticError("History did not identify a source")
    return Scene(x, tools, events, forced, local[tools], edit, order)


def joint_truth(forced):
    ids = 2 * (forced[:, 0] < 0).long() + (forced[:, 1] < 0).long()
    return torch.nn.functional.one_hot(ids, 4).double()


def diagnostic(p, y):
    if not torch.isfinite(p).all() or (p.sum(1) - 1).abs().max() > TOL:
        raise ArithmeticError("Ill-formed mass vector")
    c, d, f = heads.components(p).unbind(1)
    invalid = p.min(1).values < -1e-12
    outside = (c.abs() > 1 - f + 2e-12) | (d.abs() > f + 2e-12)
    if not torch.equal(invalid, outside):
        raise ArithmeticError("Simplex inequalities failed")
    truth = joint_truth(y)
    weight = torch.where(y[:, 0] == y[:, 1], 1.0, 3.0).to(y)
    return {
        "rows": len(y),
        "invalidRows": int(invalid.sum()),
        "negativeMass": float((-p).relu().sum()),
        "weightedSquaredError": float(
            (weight[:, None] * (p - truth).square()).sum() / weight.sum()
        ),
    }


def unit_write(x, p, r):
    """One query per row; the learned role only modulates the second slot."""
    if x.ndim != 3 or r.shape != (len(x),) or p.shape != (len(x), 4):
        raise ValueError("One role and a common posterior per input")
    c, d, _ = heads.components(p).unbind(1)
    desired = torch.stack((c, (1 - 2 * r) * d), 1)
    out = x.clone()
    # A zero contrast must not encode the role in the sign bit of zero.
    signal = desired * x[:, -2:].norm(dim=2)
    out[:, -2:, 7] = signal.masked_fill(signal == 0, 0.0)
    return out


def pair_write(x, p, r):
    return torch.stack([unit_write(x, p, q) for q in r.unbind(1)], 1)


def suffix(net, slots):
    x = slots.flatten(0, 1)
    h = net.layer(net.layer(x, 1), 2)
    return h.reshape_as(slots)


def summary(h):
    return unit(h[:, :, -2:].flatten(2))


def train_read(x, y):
    return ridge(x[: len(y)].flatten(0, 1), y.flatten())


def identical(x, y):
    return torch.equal(
        x.contiguous().view(torch.int64), y.contiguous().view(torch.int64)
    )


def revise(events):
    # Only replace mode zero of tool zero, retaining the original history.
    return ((events[0][1], events[0][1]), *events[1:])


def replay(net, v, x, p, head, expected):
    target = v.forced.gather(1, v.role)
    mask = (v.tools[:, None] == 0) & (torch.arange(2) == 0)

    def evaluate(events):
        r = roles(events, v.tools)
        edited = pair_write(x, p, r)
        h = suffix(net, edited)
        return edited, h, summary(h) @ head

    a, b, undo, again = [
        evaluate(revise(v.events) if flag else v.events)
        for flag in (False, True, False, True)
    ]
    if not identical(expected, a[2]):
        raise ArithmeticError("Replay missed original predictions")
    for before, after, back, redo in zip(a, b, undo, again, strict=True):
        if not (
            identical(before[~mask], after[~mask])
            and identical(before, back)
            and identical(after, redo)
        ):
            raise ArithmeticError("Wrong scope or nonreversible evidence")
    if not identical(a[0][:, :, :-1], b[0][:, :, :-1]):
        raise ArithmeticError("Common component corrupted")
    need = (target[:, 0] != target[:, 1])[:, None]
    moved = (a[2] > 0) != (b[2] > 0)
    new_truth = v.forced.gather(1, 1 - v.role) > 0
    old = (a[2] > 0) == new_truth
    now = (b[2] > 0) == new_truth
    return {
        "rows": int(mask.sum()),
        "writes": int((a[0][mask] != b[0][mask]).flatten(1).any(1).sum()),
        "states": int((a[1][mask] != b[1][mask]).flatten(1).any(1).sum()),
        "scores": int((a[2][mask] != b[2][mask]).sum()),
        "required": int((mask & need).sum()),
        "movedRequired": int((mask & need & moved).sum()),
        "unwanted": int((mask & ~need & moved).sum()),
        "fixed": int((mask & ~old & now).sum()),
        "lost": int((mask & old & ~now).sum()),
    }


def metric(bits, y):
    correct = bits == (y > 0)
    paired = correct.all(1)
    flip = y[:, 0] != y[:, 1]
    return {
        "hits": int(correct.sum()),
        "pairs": int(paired.sum()),
        "flipBoth": int((paired & flip).sum()),
        "holdBoth": int((paired & ~flip).sum()),
        "bothExpressions": int(correct.reshape(-1, 2, 2).all(1).sum()),
    }


def compare(a, b, labels, correction, order):
    left = a == (labels > 0)
    right = b == (labels > 0)
    gain = left.long() - right.long()
    net = int(gain.sum())

    def change(mask):
        selected = gain[mask]
        return [int((selected > 0).sum()), int((selected < 0).sum())]

    return {
        "net": net,
        "minSituation": net - int(gain.reshape(-1, 4).sum(1).max()),
        "minTool": net - int(gain.reshape(TOOLS, -1).sum(1).max()),
        "fixedLost": change(torch.ones_like(order, dtype=torch.bool)),
        "byEdit": [change(correction == k) for k in range(4)],
        "byOrder": [change(order == k) for k in range(2)],
    }


def output_features(h, p, r):
    c, d, f = heads.components(p).unbind(1)
    contrast = d[:, None] * (1 - 2 * r)
    features = torch.stack(
        (
            c[:, None].expand_as(contrast),
            contrast,
            f[:, None].expand_as(contrast),
            (c * (1 - f))[:, None].expand_as(contrast),
            contrast * f[:, None],
        ),
        2,
    )
    return unit(torch.cat((summary(h), features), 2))


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    triangle = Dory(cfg, w, parallel)
    t, v = scene(seed, 0), scene(seed, 1)
    xt = torch.cat((t.x, v.x))
    r = torch.cat((roles(t.events, t.tools), roles(v.events, v.tools)))
    target = t.forced.gather(1, t.role)
    n = len(t.x)
    if len(v.x) != ROWS or n != ROWS:
        raise ValueError("Wrong number of expressions")
    first = net.layer(xt, 0)
    second = net.layer(net.layer(first, 1), 2)
    fourth = net.layer(net.layer(second, 3), 4)
    scores = {}
    dist = {}
    for level, x in zip(LEVELS, (xt, first, second, fourth), strict=True):
        estimates = heads.fit(x, t.forced, t.tools)
        for model, p in estimates.items():
            dist[level + "_" + model] = p[n:]
            for method in METHODS:
                scores[level + "_" + model + "_" + method] = heads.decode(
                    p[n:], r[n:], method
                )
        if level == "l0":
            memory = estimates["joint"]
    written = pair_write(first, memory, r)
    train_h = suffix(net, written[:n])
    valid_h = suffix(net, written[n:])
    head = train_read(summary(train_h), target)
    scores["internal"] = summary(valid_h) @ head
    scores["before"] = summary(written[n:]) @ train_read(summary(written[:n]), target)
    plain = second[:, None].expand(-1, 2, -1, -1)
    scores["removed"] = summary(plain[n:]) @ head
    scores["unmodified"] = summary(plain[n:]) @ train_read(summary(plain[:n]), target)
    opposite = suffix(net, pair_write(first[n:], memory[n:], 1 - r[n:]))
    scores["opposite"] = summary(opposite) @ head
    output = output_features(plain, memory, r)
    scores["output"] = output[n:] @ train_read(output[:n], target)
    scores["triangle"] = summary(suffix(triangle, written[n:])) @ head
    delta = float((scores["internal"] - scores["triangle"]).abs().max())
    if delta > TOL or not torch.equal(scores["internal"] > 0, scores["triangle"] > 0):
        raise ArithmeticError("Direct expansion mismatch")
    # No validation labels participated in any of the preceding model calls.
    if any(
        not torch.isfinite(z).all() or z.shape != (ROWS, 2) for z in scores.values()
    ):
        raise ArithmeticError("Unexpected answer")
    y = v.forced.gather(1, v.role)
    diagnoses = {k: diagnostic(z, v.forced) for k, z in dist.items()}
    edits = replay(net, v, first[n:], memory[n:], head, scores["internal"])
    bits = {name: z > 0 for name, z in scores.items()}
    metrics = {name: metric(z, y) for name, z in bits.items()}
    comparisons = {
        k: compare(bits["internal"], z, y, v.correction, v.order)
        for k, z in bits.items()
        if k != "internal"
    }
    wins = {
        key: all(metrics["internal"][m] > metrics[key][m] for m in METRICS)
        and row["minTool"] > 0
        and row["minSituation"] > 0
        for key, row in comparisons.items()
    }
    return {
        "measures": metrics,
        "comparisons": comparisons,
        "strongWins": wins,
        "pass": all(wins.values()),
        "corrections": edits,
        "mass": diagnoses,
        "triangularError": delta,
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {}
    aggregate = {}
    corrections = Counter()
    distributions = {}
    wins = Counter()
    best_by_seed = []
    for s in SEEDS:
        a = trial(s)
        result[str(s)] = a
        corrections.update(a["corrections"])
        wins.update(a["strongWins"])
        for name, m in a["measures"].items():
            aggregate.setdefault(name, Counter()).update(m)
        for name, entry in a["mass"].items():
            distributions.setdefault(name, Counter()).update(entry)
        best_by_seed.append(
            max(
                v["hits"] for k, v in a["measures"].items() if k.split("_")[0] in LEVELS
            )
        )
    return {
        "seeds": result,
        "aggregate": aggregate,
        "corrections": corrections,
        "massSums": distributions,
        "winsByControl": wins,
        "oracleDirectHits": best_by_seed,
        "otherModesAndRestorationVerified": True,
        "strictPass": all(row["pass"] for row in result.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
