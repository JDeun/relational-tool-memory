"""MURRELET. Compare posterior averaging before and after reading each command."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_bustard as b
import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

D = b.D
AMPLITUDE = 9 / 8
SCALES = (0.5, 1, 2, 4)
WRITES = ("internal", "mixFirst", "raw")
DOWN = "model.layers.1.mixer.down_proj"


def draw(seed, axis, prob, n):
    rng = torch.Generator().manual_seed(seed)
    group = torch.randperm(n, generator=rng) % 4
    commands = 2 * torch.randint(2, (n, 2), generator=rng) - 1
    x = (
        torch.randn((n, 2, 8), generator=rng, dtype=D)
        + AMPLITUDE * commands[:, :, None] * axis
    )
    r = torch.randint(2, (n,), generator=rng)
    passive = r ^ (torch.randint(4, (n,), generator=rng) == 0).long()
    s = r ^ (torch.rand(n, generator=rng, dtype=D) >= prob[group]).long()
    return b.Episode(b.Visible(x, group, passive), commands, r, s)


def same(x, y):
    return (
        x.shape == y.shape
        and x.dtype == y.dtype
        and torch.equal(
            x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        )
    )


def coefficient(x, sign):
    if (
        not ((sign == 1) | (sign == -1)).all()
        or not (sign == 1).any()
        or not (sign == -1).any()
    ):
        raise ValueError("both command signs required")
    return (x[sign == 1].mean(0) - x[sign == -1].mean(0)) / 2


def reliability(history, edit=False):
    return b.reliability(history.visible.group, history.authority, history.probe, edit)


class Features(NamedTuple):
    original: torch.Tensor
    raw: torch.Tensor
    values: dict


def features(x, h, q, axis, projection):
    def mix(pair):
        return b.mixture(pair[:, :, None, :], q[:, :, None])

    original = mix(h)
    return Features(
        original,
        mix(x),
        {
            "internal": b.mixture((h @ projection).tanh()[:, :, None], q),
            "mixFirst": (original @ projection).tanh(),
            "raw": b.mixture((x @ axis).tanh()[:, :, None], q),
        },
    )


def write(feats, name, scale):
    original = feats.raw if name == "raw" else feats.original
    if name == "unwritten":
        return original
    if name not in WRITES:
        raise ValueError("unknown projection")
    result = original.clone()
    result[..., 0] = scale * feats.values[name]
    return result


def restore(written, coordinate):
    result = written.clone()
    result[..., 0] = coordinate
    return result


def hidden(net, written):
    rows = written.flatten(0, 1)[:, None]
    return net.layer(rows, 1)[:, 0].reshape_as(written)


class Model(NamedTuple):
    axis: torch.Tensor
    projection: torch.Tensor
    scales: dict
    heads: dict


def train(net, history, validation):
    inp = history.visible
    h = net.layer(inp.vectors, 0)
    axis = coefficient(inp.vectors, history.order)
    projection = coefficient(h, history.order)
    belief = reliability(history)
    p = b.plan(inp, axis, belief)
    # Equal weight for the passive branch and the actual historical measurement.
    checked = b.choose(
        p.q, torch.ones_like(history.probe, dtype=torch.bool), history.probe
    )
    train_q = torch.stack((p.q[:, 0], checked), 1)
    fitting = features(inp.vectors, h, train_q, axis, projection)
    labels = b.labels(history)[:, None].expand(-1, 2)
    v = validation.visible
    val_plan = b.plan(v, axis, belief)
    held = features(v.vectors, net.layer(v.vectors, 0), val_plan.q, axis, projection)
    target = b.labels(validation) > 0
    scales, heads, selection = {}, {}, {}
    for name in (*WRITES, "unwritten"):
        hits = []
        candidates = SCALES if name in WRITES else (1,)
        for scale in candidates:
            w = b.ridge(hidden(net, write(fitting, name, scale)), labels)
            scores = hidden(net, write(held, name, scale)) @ w
            pred = b.choose(scores, val_plan.request, validation.probe)
            count = int(((pred > 0) == target).sum())
            if not hits or count > max(hits):
                scales[name] = scale
                heads[name] = w
            hits.append(count)
        selection[name] = hits
    return Model(axis, projection, scales, heads), {
        "scales": scales,
        "validationHits": selection,
        "validationCalls": int(val_plan.request.sum()),
    }


class Prepared(NamedTuple):
    belief: torch.Tensor
    request: torch.Tensor
    q: torch.Tensor
    original0: torch.Tensor
    written: torch.Tensor
    hidden: torch.Tensor
    unscaled: torch.Tensor
    scores: dict


def commit(net, visible, history, model, edit=False):
    belief = reliability(history, edit)
    policy = b.plan(visible, model.axis, belief)
    x = visible.vectors
    h = net.layer(x, 0)
    feats = features(x, h, policy.q, model.axis, model.projection)
    original0 = feats.original[..., 0].clone()
    written = write(feats, "internal", model.scales["internal"])
    if not same(restore(written, original0), feats.original):
        raise ArithmeticError("overwritten coordinate not recoverable")
    projected = hidden(net, written)
    read = model.heads["internal"]
    scores = {
        "internal": projected @ read,
        "zero": written[..., 0],
        "fold": b.folded(net, written, read),
        "paired": policy.direct,
    }
    if not same(feats.values["raw"], policy.direct):
        raise ArithmeticError("policy mismatch")
    for name in ("mixFirst", "raw", "unwritten"):
        scores[name] = (
            hidden(net, write(feats, name, model.scales[name])) @ model.heads[name]
        )
    opposite = features(x, h, 1 - policy.q, model.axis, model.projection)
    scores["opposite"] = (
        hidden(net, write(opposite, "internal", model.scales["internal"])) @ read
    )
    if not all(torch.isfinite(s).all() for s in scores.values()):
        raise ArithmeticError("nonfinite branch")
    unscaled = torch.stack((feats.values["internal"], feats.values["mixFirst"]), 2)
    return Prepared(
        belief,
        policy.request,
        policy.q,
        original0,
        written,
        projected,
        unscaled,
        scores,
    )


def sequence(p):
    return (
        p.request,
        p.q,
        p.original0,
        p.written,
        p.hidden,
        p.unscaled,
        *p.scores.values(),
    )


def equal(left, right):
    return same(left.belief, right.belief) and all(
        same(x, y) for x, y in zip(sequence(left), sequence(right), strict=True)
    )


def changes(a, b1):
    return int((a != b1).reshape(len(a), -1).any(1).sum())


def revision(old, new, undo, again, test):
    if not equal(old, undo) or not equal(new, again):
        raise ArithmeticError("rollback or reapplication")
    mask = test.visible.group == 0
    if not same(old.belief[1:], new.belief[1:]) or not all(
        same(x[~mask], y[~mask])
        for x, y in zip(sequence(old), sequence(new), strict=True)
    ):
        raise ArithmeticError("unrelated rows changed")

    def selected(p, key):
        value = getattr(p, key) if key in p._fields else p.scores[key]
        return b.choose(value, p.request, test.probe)

    def changed(key):
        return changes(selected(old, key), selected(new, key))

    x, y = selected(old, "internal"), selected(new, "internal")
    return {
        "affected": int(mask.sum()),
        "belief": int(old.belief[0] != new.belief[0]),
        "plannedRequest": changes(old.request, new.request),
        "additionalCalls": int((~old.request & new.request).sum()),
        "droppedCalls": int((old.request & ~new.request).sum()),
        "allBranchWrite": changes(old.written, new.written),
        "selectedOriginal0": changed("original0"),
        "selectedWrite": changed("written"),
        "selectedHidden": changed("hidden"),
        "selectedScores": changes(x, y),
        "selectedBits": changes(x > 0, y > 0),
        "directBits": changes(selected(old, "paired") > 0, selected(new, "paired") > 0),
        "restored": len(mask),
        "reapplied": len(mask),
        "unrelatedPreserved": int((~mask).sum()),
    }


def score(test, prob, prep, oracle):
    # Policy and all response tables are already frozen. A skipped branch
    # always selects column zero, irrespective of the potential response.
    def pick(x, buy):
        return b.choose(x, buy, test.probe)

    routes = {k: (pick(s, prep.request), prep.request) for k, s in prep.scores.items()}
    for k, ask in (("passive", False), ("always", True)):
        buy = torch.full_like(prep.request, ask)
        routes[k] = (pick(prep.scores["paired"], buy), buy)
        routes[k + "Internal"] = (pick(prep.scores["internal"], buy), buy)
    routes["oracle"] = (pick(oracle.direct, oracle.request), oracle.request)
    truth = b.labels(test) > 0
    ref = (routes["internal"][0] > 0) == truth
    match = prob[test.visible.group]
    group = {
        "all": torch.ones_like(truth),
        "strong": (match - 0.5).abs() > 0.25,
        "weak": (match - 0.5).abs() <= 0.25,
        "positive": match > 0.5,
        "negative": match < 0.5,
        "checked": prep.request,
        "skipped": ~prep.request,
        "orderedSame": test.order[:, 0] == test.order[:, 1],
        "orderedDifferent": test.order[:, 0] != test.order[:, 1],
        **{"type" + str(i): test.visible.group == i for i in range(4)},
    }
    arms = {
        name: {
            k: b.count((value > 0) == truth, buy, mask, ref)
            for k, mask in group.items()
        }
        for name, (value, buy) in routes.items()
    }
    err = float((prep.scores["internal"] - prep.scores["fold"]).abs().max())
    if err > 1e-9:
        raise ArithmeticError("down projection contraction")
    first, second = pick(prep.unscaled, prep.request).unbind(1)
    return {
        "arms": arms,
        "beforeScale": {
            "changedSigns": changes(first > 0, second > 0),
            "sumAbsReadFirst": float(first.abs().sum()),
            "sumAbsMixFirst": float(second.abs().sum()),
            "sumAbsDifference": float((first - second).abs().sum()),
        },
        "maxError": err,
        "disagreements": changes(routes["internal"][0] > 0, routes["fold"][0] > 0),
        "branchDisagreements": int(
            ((prep.scores["internal"] > 0) != (prep.scores["fold"] > 0)).sum()
        ),
        "changedSelectedCoordinate": changes(
            pick(prep.original0, prep.request), pick(prep.written[..., 0], prep.request)
        ),
    }


@torch.inference_mode()
def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=2)
    net = Dory(cfg, w, recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    axis = torch.randn(8, generator=rng, dtype=D)
    axis /= axis.norm()
    prob = torch.tensor([7, 1, 5, 3], dtype=D)[torch.randperm(4, generator=rng)] / 8
    history = draw(seed + 200, axis, prob, 512)
    validation = draw(seed + 300, axis, prob, 256)
    model, selection = train(net, history, validation)
    # The held-out split is first created after all three scale choices.
    test = draw(seed + 400, axis, prob, 1024)
    revisions = [
        commit(net, test.visible, history, model, e) for e in (False, True, False, True)
    ]
    oracle = b.plan(test.visible, AMPLITUDE * axis, prob)
    return {
        "seed": seed,
        "seeds": {
            "axisPermutation": seed + 100,
            "train": seed + 200,
            "selection": seed + 300,
            "test": seed + 400,
        },
        "trueAgreement": prob.tolist(),
        "estimate": revisions[0].belief.tolist(),
        "selection": selection,
        "revision": revision(*revisions, test),
        **score(test, prob, revisions[0], oracle),
    }


def summary(rows):
    combined = {}
    for name, groups in rows[0]["arms"].items():
        combined[name] = {}
        for group, fields in groups.items():
            sums = {k: sum(row["arms"][name][group][k] for row in rows) for k in fields}
            if group == "all":
                for key in ("hits", "utility64"):
                    diffs = [
                        row["arms"]["internal"][group][key]
                        - row["arms"][name][group][key]
                        for row in rows
                    ]
                    sums[key + "Gap"] = sum(diffs)
                    sums[key + "MinLeave"] = sum(diffs) - max(diffs)
            combined[name][group] = sums
    rev = {k: sum(row["revision"][k] for row in rows) for k in rows[0]["revision"]}
    selected = {
        k: dict(Counter(str(row["selection"]["scales"][k]) for row in rows))
        for k in WRITES
    }
    return {
        "arms": combined,
        "beforeScale": {
            k: sum(r["beforeScale"][k] for r in rows) for k in rows[0]["beforeScale"]
        },
        "revision": rev,
        "selection": {
            "scaleCounts": selected,
            "validationCalls": sum(row["selection"]["validationCalls"] for row in rows),
        },
        "maxError": max(row["maxError"] for row in rows),
        **{
            k: sum(row[k] for row in rows)
            for k in (
                "disagreements",
                "branchDisagreements",
                "changedSelectedCoordinate",
            )
        },
        "strictGate": all(
            min(t["all"]["hitsGap"], t["all"]["hitsMinLeave"]) > 0
            for name, t in combined.items()
            if name not in ("internal", "oracle")
        ),
        "storedOriginalFP64PerBranch": 1,
        "note": "Positive gaps and fixes favor internal. Utility64 is 64 times hits minus calls. Except for the fixed policies and the known oracle, every method uses the same learned input policy. Zero reads the written coordinate. Unwritten uses an independently trained head on the ordinary weighted row after the MLP. MixFirst projects after blending. Raw writes in the input mixture. Paired directly combines the two learned input projections. Fold contracts the same down projection. Passive and always are direct controls, with Internal variants. The true axis is scaled only for the oracle. An edit rebuilds from the original paired history and current inputs. One saved scalar reverses the overwrite on an existing row but does not recreate both original command vectors. All three hypothetical branches are computed for audit. No runtime or memory measurement.",
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [trial(seed) for seed in range(3202001, 3202009)]
    print(
        json.dumps(
            {"scales": SCALES, "trials": rows, "summary": summary(rows)},
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
