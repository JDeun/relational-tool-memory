"""SMEW. A two-coordinate conditional write and its decision-only shortcut."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_goldcrest as g
import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

D = torch.float64
SCALE = 7 / 4
DOWN = "model.layers.1.mixer.down_proj"
CANDIDATES = ("internal", "mlp")


def sample(net, axes, seed, n):
    gen = torch.Generator().manual_seed(seed)
    signs = 2 * torch.randint(2, (n, 4), generator=gen) - 1
    command, result = signs[:, :2], signs[:, 2:]
    x = torch.randn((n, 3, 8), generator=gen, dtype=D)
    x[:, :2] += SCALE * command[:, :, None] * axes[0]
    x[:, 2] += SCALE * (result.double() @ axes[1:])
    forced = result.gather(1, (command > 0).long())
    return g.Sample(
        x, net.layer(x, 0), command.double(), result.double(), forced.double()
    )


def difference(x, y):
    """Equal-prior unit-covariance coefficient, without fitting an intercept."""
    if not ((y == 1) | (y == -1)).all() or not (y > 0).any() or not (y < 0).any():
        raise ValueError("need both signed classes")
    return (x[y > 0].mean(0) - x[y < 0].mean(0)) / 2


def estimate(fields, labels):
    command = difference(fields[:, :2].flatten(0, 1), labels.command.flatten())
    outcome = torch.stack([difference(fields[:, 2], y) for y in labels.result.T], 1)
    return command, outcome


def source(rows, coef):
    # A fixed-width reduction also gives the same rounding after row selection.
    return (rows * coef).sum(1).tanh()


def endpoints(last, head):
    return (last @ head[1]).tanh()


def combine(s, ab):
    a, b = ab.unbind(1)
    return (a + b) / 2 + s * ((b - a) / 2)


def inject(last, s, ab):
    a, b = ab.unbind(1)
    result = last.clone()
    result[:, 0] = (a + b) / 2
    result[:, 1] = s * ((b - a) / 2)
    return result


def details(data, role, head):
    x = data.signals
    s = source(x[:, role], head[0])
    ab = endpoints(x[:, 2], head)
    state = inject(data.h[:, 2], s, ab)
    return state, s, ab


def classify(score, threshold):
    return score > 0, score.abs() >= threshold


class Decision(NamedTuple):
    positive: torch.Tensor
    high: torch.Tensor
    skipped: torch.Tensor


def shortcut(rows, ab, cmd, threshold):
    """For bit and confidence bin only. Never return a proxy continuous score."""
    if (
        not math.isfinite(threshold)
        or threshold < 0
        or not torch.isfinite(ab).all()
        or (ab.abs() > 1).any()
    ):
        raise ValueError("invalid endpoints or threshold")
    a, b = ab.unbind(1)
    pos, high = classify(a, threshold)
    p2, h2 = classify(b, threshold)
    # Allow ample roundoff for the sum, difference, product and final add.
    # Near 0, +/-threshold or an equality we deliberately compute the command.
    eps = 64 * torch.finfo(ab.dtype).eps * (1 + threshold)
    far = (ab.abs() > eps) & ((ab.abs() - threshold).abs() > eps)
    skip = (
        (pos == p2)
        & (high == h2)
        & far.all(1)
        & (threshold > eps)
        & ((a - b).abs() > eps)
    )
    need = ~skip
    if need.any():
        s = source(rows[need], cmd)
        p, h = classify(combine(s, ab[need]), threshold)
        pos[need] = p
        high[need] = h
    return Decision(pos, high, skip)


def pass_mlp(net, state):
    return net.layer(state[:, None], 1)[:, 0]


def fit(net, training, validation):
    heads = {
        "input": estimate(training.signals, training),
        "l0": estimate(training.h, training),
        "ridge": g.parts(training.signals, training),
        "both": g.regress(lambda r: g.two(net, training.h, r), training),
    }

    def transformed(role):
        return pass_mlp(net, details(training, role, heads["input"])[0])

    heads["mlp"] = g.regress(transformed, training)
    heads["collapsed"] = net.w[DOWN + ".weight"].T @ heads["mlp"]
    # No mode contributes an answer to a different request. Only selection
    # split margins, across both roles, set the fixed evaluation threshold.
    margins = torch.cat(
        [details(validation, m, heads["input"])[0][:, :2].sum(1).abs() for m in (0, 1)]
    )
    threshold = float(torch.quantile(margins, 0.5))
    return heads, threshold


class Read(NamedTuple):
    state: torch.Tensor
    hidden: torch.Tensor
    scores: dict
    decision: Decision


def predict(net, data, role, heads, threshold, axes):
    x, h = data.signals, data.h
    inp = heads["input"]
    # Decision-only pass uses no previously materialized command or score.
    quick = shortcut(x[:, role], endpoints(x[:, 2], inp), inp[0], threshold)
    state, s, ab = details(data, role, inp)
    hidden = pass_mlp(net, state)
    if not g.same(state[:, 2:], h[:, 2, 2:]):
        raise ArithmeticError("unrelated coordinates changed")
    direct = combine(s, ab)
    high_head = heads["l0"]
    l0 = combine(source(h[:, role], high_head[0]), endpoints(h[:, 2], high_head))
    read = heads["mlp"]
    bias = net.w.get(DOWN + ".bias")
    fold = state @ read + g.mlp(net, state).relu().square() @ heads["collapsed"]
    if bias is not None:
        fold = fold + bias @ read
    scores = {
        "internal": state[:, :2].sum(1),
        "direct": direct,
        "weighted": g.compose(s, ab),
        "mlp": hidden @ read,
        "fold": fold,
        "l0": l0,
        "inputRidge": g.direct(x, role, heads["ridge"]),
        "both": g.two(net, h, role) @ heads["both"],
        "removed": h[:, 2, :2].sum(1),
        "removedMlp": pass_mlp(net, h[:, 2]) @ read,
        "oracle": g.compose(
            source(x[:, role], SCALE * axes[0]),
            endpoints(x[:, 2], (None, SCALE * axes[1:].T)),
        ),
    }
    if not all(torch.isfinite(v).all() for v in scores.values()):
        raise ArithmeticError("nonfinite readout")
    for name in ("internal", "direct"):
        pos, high = classify(scores[name], threshold)
        if not torch.equal(pos, quick.positive) or not torch.equal(high, quick.high):
            raise ArithmeticError("unsafe shortcut")
    return Read(state, hidden, scores, quick)


def replay(left, right):
    if not g.same(left.state, right.state) or not g.same(left.hidden, right.hidden):
        raise ArithmeticError("state replay")
    if not all(g.same(v, right.scores[k]) for k, v in left.scores.items()):
        raise ArithmeticError("score replay")
    if not all(
        torch.equal(u, v) for u, v in zip(left.decision, right.decision, strict=True)
    ):
        raise ArithmeticError("selection replay")


def contrast(bits, target, baseline):
    stats = g.measure(bits, target, baseline)
    right = (bits == target).all(1)
    best = (baseline == target).all(1)
    stats["pairFixOverArm"] = int((best & ~right).sum())
    stats["pairLossOverArm"] = int((right & ~best).sum())
    return stats


def assess(net, data, heads, threshold, axes):
    # Four independent computations. The second pass changes the selected
    # source. The third withdraws that edit and the fourth reapplies it.
    a, b, undo, again = [
        predict(net, data, r, heads, threshold, axes) for r in (0, 1, 0, 1)
    ]
    replay(a, undo)
    replay(b, again)
    bits = {k: torch.stack([a.scores[k], b.scores[k]], 1) > 0 for k in a.scores}
    # Re-evaluate each wrong choice, without borrowing the other mode's bit.
    wrong = [details(data, 1 - r, heads["input"])[0] for r in (0, 1)]
    bits["reversed"] = torch.stack([t[:, :2].sum(1) for t in wrong], 1) > 0
    bits["reversedMlp"] = (
        torch.stack([pass_mlp(net, t) @ heads["mlp"] for t in wrong], 1) > 0
    )
    bits["shortcut"] = torch.stack([v.decision.positive for v in (a, b)], 1)
    measures = {
        ref: {k: contrast(z, data.forced > 0, bits[ref]) for k, z in bits.items()}
        for ref in CANDIDATES
    }
    errors = {}
    for name, ref in (
        ("direct", "internal"),
        ("weighted", "internal"),
        ("fold", "mlp"),
    ):
        errors[name] = {
            "maxError": max(
                float((v.scores[name] - v.scores[ref]).abs().max()) for v in (a, b)
            ),
            "differentBits": int((bits[name] != bits[ref]).sum()),
        }
    skipped = [int(v.decision.skipped.sum()) for v in (a, b, undo, again)]
    selection_errors = []
    for v in (a, b, undo, again):
        full_pos, full_high = classify(v.scores["internal"], threshold)
        selection_errors.append(
            {
                "sign": int((v.decision.positive != full_pos).sum()),
                "bucket": int((v.decision.high != full_high).sum()),
            }
        )
    n = len(data.signals)
    return {
        "arms": measures["internal"],
        "mlpArms": measures["mlp"],
        "checks": errors,
        "threshold": threshold,
        "selection": {
            "situations": n,
            "requests": 2 * n,
            "skipped": sum(skipped[:2]),
            "dots": 6 * n - sum(skipped[:2]),
            "editSequenceSkipped": skipped,
            "dotsForFourFreshPasses": 12 * n - sum(skipped),
            "editDotsWithEndingCached": n - skipped[1],
            "editSequenceErrors": selection_errors,
            "positiveAndBucketExact": not any(
                sum(r.values()) for r in selection_errors
            ),
            "changedBins": int((a.decision.high != b.decision.high).sum()),
        },
        "changedStateRows": int((a.state != b.state).any(1).sum()),
        "changedHiddenRows": int((a.hidden != b.hidden).any(1).sum()),
        "changedScores": {
            name: int((a.scores[name] != b.scores[name]).sum()) for name in CANDIDATES
        },
        "replayed": True,
    }


@torch.inference_mode()
def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=3)
    net = Dory(cfg, w, recurrent)
    rng = torch.Generator().manual_seed(seed + 400)
    axes = torch.linalg.qr(torch.randn((8, 3), dtype=D, generator=rng))[0].T
    heads, threshold = fit(
        net, sample(net, axes, seed + 100, 512), sample(net, axes, seed + 200, 128)
    )
    test = sample(net, axes, seed + 300, 512)
    return {
        "seed": seed,
        "seeds": {
            "train": seed + 100,
            "select": seed + 200,
            "test": seed + 300,
            "axes": seed + 400,
        },
        **assess(net, test, heads, threshold, axes),
    }


def compare(trials, key, ref):
    result = {}
    for arm in trials[0][key]:
        rows = [t[key][arm] for t in trials]
        entry = {k: sum(row[k] for row in rows) for k in rows[0]}
        for metric in ("hits", "pairs"):
            gaps = [t[key][ref][metric] - t[key][arm][metric] for t in trials]
            entry[metric + "Gap"] = sum(gaps)
            entry[metric + "MinLeave"] = sum(gaps) - max(gaps)
        result[arm] = entry
    return result


def summary(trials):
    select = [t["selection"] for t in trials]
    cost = {
        k: sum(r[k] for r in select)
        for k in (
            "requests",
            "situations",
            "skipped",
            "dots",
            "dotsForFourFreshPasses",
            "editDotsWithEndingCached",
            "changedBins",
        )
    }
    cost["dotsPerRequest"] = cost["dots"] / cost["requests"]
    cost["dotsWithSharedEnding"] = cost["dots"] - 2 * cost["situations"]
    cost["sharedDotsPerRequest"] = cost["dotsWithSharedEnding"] / cost["requests"]
    cost["fullDotsWithSharedEnding"] = 4 * cost["situations"]
    cost["fullDotsPerRequest"] = 3
    cost["selectionExact"] = all(r["positiveAndBucketExact"] for r in select)
    cost["editSequenceSkipped"] = [
        sum(r["editSequenceSkipped"][j] for r in select) for j in range(4)
    ]
    checks = {
        name: {
            "maxError": max(t["checks"][name]["maxError"] for t in trials),
            "differentBits": sum(t["checks"][name]["differentBits"] for t in trials),
        }
        for name in trials[0]["checks"]
    }
    comparisons = {
        "arms": compare(trials, "arms", "internal"),
        "mlpArms": compare(trials, "mlpArms", "mlp"),
    }
    accuracy = {
        ref: all(
            min(
                row[k] for k in ("hitsGap", "pairsGap", "hitsMinLeave", "pairsMinLeave")
            )
            > 0
            for name, row in comparisons[key].items()
            if name != ref
        )
        for key, ref in (("arms", "internal"), ("mlpArms", "mlp"))
    }
    return {
        **comparisons,
        "strictAccuracyOnly": accuracy,
        "checks": checks,
        "selection": cost,
        "allReplayed": all(t["replayed"] for t in trials),
        "changedStateRows": sum(t["changedStateRows"] for t in trials),
        "changedHiddenRows": sum(t["changedHiddenRows"] for t in trials),
        "changedScores": {
            k: sum(t["changedScores"][k] for t in trials) for k in CANDIDATES
        },
        "logicalCost": {
            "inputReaderFP64": 24,
            "mlpReadFP64": 8,
            "foldAdditionalFP64": 13,
            "cachedEndpointFP64": 2,
            "originalLastRowFP64": 8,
            "mlpUpDownRows": {
                "internal": [0, 0],
                "direct": [0, 0],
                "mlp": [1, 1],
                "fold": [1, 0],
                "both": [2, 2],
            },
        },
        "note": "Arms use the coordinate sum as reference. MlpArms uses the ridge reader after layer 1. Positive gaps and fixes favor the corresponding reference. Removal leaves the original ending unchanged. Reversal selects the other command. Only the bit and high/low bucket may skip, for either direct or coordinate decisions. Threshold is the median over both selection roles. Dots count width-eight relation projections, not model layers or selection costs. Cached ending reuses only the two role-independent endpoints. Edit sequence counts include fresh A,B,A,B calls. No latency or RSS observations.",
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trials = [trial(seed) for seed in range(3103001, 3103009)]
    print(
        json.dumps(
            {"trials": trials, "summary": summary(trials)},
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
