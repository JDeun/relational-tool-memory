"""GAFF. Separate predicate, negation and final command in a toy Dory."""

import json

import rtm_repair_memodaydory_gaff_ops as op
import torch
from rtm_repair_memodaydory_gaff_cases import examples, grade, observations
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

TRAIN = 512
SEEDS = range(995301, 995309)
TOL = 1e-9


def unique(rows):
    i = torch.arange(rows).reshape(-1, 16)
    return [i[:, idx].flatten() for idx in ([0, 8], [0, 4], [0, 1, 2, 3])]


def views(net, x):
    body = x.reshape(-1, 3, 8)
    out = {}
    for j in (-1, 0, 1, 2):
        if j >= 0:
            body = net.layer(body, j)
        if j != 1:
            out[j] = body[:, 1:].reshape(len(x), 3, 16)
    return out


def suffix(net, state):
    h = net.layer(state.positions(), 1)
    return net.layer(h, 2).flatten(1)


def check_equal(x, y):
    if not torch.equal(
        x.contiguous().view(torch.int64), y.contiguous().view(torch.int64)
    ):
        raise ArithmeticError("Replay mismatch")


def maximum(x, y):
    diff = (x - y).abs()
    if not torch.isfinite(diff).all():
        raise ArithmeticError("Nonfinite states")
    return float(diff.max())


def roll(op0):
    def shift(x):
        return x.reshape(-1, 4).roll(1, 1).flatten()

    return op.Operator(shift(op0.slope), shift(op0.offset), shift(op0.constant))


@torch.no_grad()
def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    control = Dory(cfg, w, parallel)
    features = views(net, examples(seed))
    y = observations().repeat(TRAIN // 16, 1)
    ids = unique(TRAIN)
    scores = {}
    for j, name in ((-1, "raw"), (0, "direct0"), (2, "direct2")):
        inp = features[j]
        model = op.learn(inp[:TRAIN], y, ids)
        for hard in (True, False):
            scores[name + ("Bit" if hard else "")] = op.compose(
                *op.probes(inp, model, hard)
            )
    x = features[0]
    model = op.learn(x[:TRAIN], y, ids)
    _, n, c = op.probes(x, model)
    base = op.start(x[:, 0])
    first = op.apply(base, n, model)
    second = op.apply(first, c, model)
    opposite = op.apply(op.apply(base, c, model), n, model)
    native = suffix(net, second)
    dual = suffix(control, second)
    head = op.ridge(op.unit(native[:TRAIN]), y[:, 5])

    def read(u):
        return op.unit(u) @ head

    scores.update(
        internal=read(native),
        triangle=read(dual),
        reversed=read(suffix(net, opposite)),
        removed=read(suffix(net, base)),
        kernel=op.product(x[:TRAIN], x, y[:, 5]),
    )
    err = {
        "linear": maximum(scores["direct0"], second.value @ model.body),
        "states": maximum(native, dual),
        "readout": maximum(scores["internal"], scores["triangle"]),
    }
    # Only the last instruction is changed. Recompute the first operation
    # independently and compare to the frozen prefix, undo and reapply.
    alt = roll(c)
    changed = op.apply(first, alt, model)

    def replay(final, target):
        restored = op.apply(op.start(x[:, 0]), n, model)
        check_equal(first.value, restored.value)
        check_equal(first.length, restored.length)
        revised = op.apply(restored, final, model)
        check_equal(target.value, revised.value)
        check_equal(target.length, revised.length)
        check_equal(suffix(net, target), suffix(net, revised))

    replay(alt, changed)
    replay(c, second)
    replay(alt, changed)
    # Match changed commands to independent full computations on their rows.
    shifted = native.reshape(-1, 4, native.shape[-1]).roll(1, 1).flatten(0, 1)
    check_equal(suffix(net, changed), shifted)
    if not all(torch.isfinite(v).all() for v in scores.values()):
        raise ArithmeticError("Nonfinite scores")
    decisions = {k: (v[TRAIN:] > 0).long().tolist() for k, v in scores.items()}
    proof = {
        "maxError": err,
        "overridesRecognized": int(c.constant[TRAIN:].sum()),
        "changedDecisions": int(
            (
                (read(suffix(net, changed))[TRAIN:] > 0)
                != (scores["internal"][TRAIN:] > 0)
            ).sum()
        ),
        "withdrawReapply": True,
    }
    return decisions, proof


def report():
    groups = {}
    details = {}
    for seed in SEEDS:
        predictions, proof = trial(seed)
        one = grade(predictions)
        details[str(seed)] = {
            **proof,
            "hits": {k: v["hits"] for k, v in one["arms"].items()},
        }
        for k, v in predictions.items():
            groups.setdefault(k, []).extend(v)
    all_rows = grade(groups)
    same = groups["triangle"] == groups["internal"] and all(
        max(v["maxError"].values()) <= TOL for v in details.values()
    )
    return {
        "perSeed": details,
        "total": all_rows,
        "matchesContraction": same,
        "candidate": not same
        and all(
            r["delta"] > 0 and r["worstLeaveOneOut"] > 0
            for r in all_rows["comparisons"].values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
