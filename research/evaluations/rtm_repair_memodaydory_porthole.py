"""PORTHOLE. Keep unsigned probability and isolate the layer's odd residual."""

from itertools import product

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet as g
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_jackstay as j
import torch

SEEDS = range(1515101, 1515109)
ARMS = ("ordinary", "mixed")


def mixed(v):
    """Use complementary inputs for each edit, balanced over the eight tools."""
    group = (torch.arange(len(v.x)) // 8) % 4
    parity = (group == 1) | (group == 2)
    keep = parity == ((v.tools + v.correction) % 2).bool()
    if not (
        torch.bincount(v.tools[keep] * 4 + v.correction[keep], minlength=32) == 4
    ).all():
        raise ArithmeticError("Expected two situations and two expressions per edit")
    return v._replace(**{k: z[keep] for k, z in v._asdict().items() if k != "events"})


def training(full):
    arms = {
        "ordinary": {p: law.ordinary_only(v) for p, v in full.items()},
        "mixed": {p: mixed(v) for p, v in full.items()},
    }
    for p in law.PANELS:
        if not torch.equal(arms["ordinary"][p].tools, arms["mixed"][p].tools):
            raise ArithmeticError("Different per-tool training budget")
    return arms


def remap(w):
    # [x+, dh-dx] dot [b,c] = [x+,dh] dot [b-Pc,c],
    # where P deletes the four unsigned entries and preserves signed entries.
    if w.shape != (17,):
        raise ValueError("Expected intercept and two eight-dimensional blocks")
    z = w.clone()
    z[5:9] -= w[13:17]
    return z


def main(pair):
    dx, dh = r.difference(pair)
    return r.join(pair.xp, dh - dx)


def one_more(net, pair):
    if net.c["layer_types"][1] != "mlp":
        raise ValueError("Need a position-wise second layer")
    a, b = (net.layer(x, 1) for x in (pair.hp, pair.hm))
    dx, _ = r.difference(pair)
    return r.join(pair.xp, (a - b) / 2 - dx)


def features(net, prefix, empty, pair):
    out = r.features(pair, prefix.clean)
    out["signedOnly"] = out.pop("internal")
    out["internal"] = main(pair)
    out["uncorrected"] = r.join(pair.xp, r.difference(pair)[1])
    out["mlp"] = one_more(net, pair)
    blank = r.write(net, empty, pair.mass[:, 0], pair.table)
    out["blank"] = main(blank)
    out["blankMlp"] = one_more(net, blank)
    return out


def heads(net, train, estimates, empty):
    designs, labels = [], []
    for k, t in train.items():
        prefix = r.prepare(net, t)
        events = cw.evidence(t)
        probs = r.transport(r.cut(estimates[k], slice(len(t.x))))
        for history in (events.original, events.measured):
            table = cw.infer(history)[t.tools]
            pair = r.write(net, prefix, probs.joint, table)
            designs.append(features(net, prefix, empty, pair))
            labels.append(cw.target(t.forced, table))
    y = torch.cat(labels)
    return {
        k: cw.b.train_read(r.bias(torch.cat([d[k] for d in designs])), y)
        for k in designs[0]
    }


def predict(net, v, prefix, empty, a, estimate, table, w):
    pair = r.write(net, prefix, a.joint, table)
    design = features(net, prefix, empty, pair)
    pred = {k: r.bias(x) @ w[k] for k, x in design.items()}
    pos, neg = (cw.layer(net, v.x, z) for z in (pair.xp, pair.xm))
    if not cw.b.identical(pos[:, :, :-1], neg[:, :, :-1]):
        raise ArithmeticError("Prefix changed")
    recurrent = pair._replace(hp=pos[:, :, -1], hm=neg[:, :, -1])
    pred["triangle"] = pred["internal"]
    pred["internal"] = r.bias(main(recurrent)) @ w["internal"]
    mapped = r.bias(design["uncorrected"]) @ remap(w["internal"])
    err = max(
        cw.c.equal_scores(pred["internal"], z) for z in (pred["triangle"], mapped)
    )
    err = max(
        err,
        cw.c.equal_scores(pred["mlp"], r.bias(one_more(net, recurrent)) @ w["mlp"]),
        float((pair.hp - recurrent.hp).abs().max()),
        float((pair.hm - recurrent.hm).abs().max()),
    )
    if not err <= 1e-9:
        raise ArithmeticError("Layer round trip failed")
    opposite = pair._replace(xp=pair.xm, xm=pair.xp, hp=pair.hm, hm=pair.hp)
    pred["reversed"] = r.bias(main(opposite)) @ w["internal"]
    pred["removed"] = r.bias(torch.zeros_like(design["internal"])) @ w["internal"]
    for key, mass in (
        ("joint", a.joint),
        ("product", a.product),
        ("bins", estimate.joint),
        ("binProduct", estimate.product),
        ("hardLogit", cw.probabilities(a.hard)),
    ):
        pred[key] = j.direct(mass, table)
    pred["binary"] = cw.target(a.hard, table)
    pred["softBinary"] = cw.target(a.soft, table)
    if not all(
        z.shape == table.shape[:2] and z.isfinite().all() for z in pred.values()
    ):
        raise ArithmeticError("Bad prediction")
    return pair, pred, err


def replay(net, v, prefix, e, probs, w, start, end):
    def rebuild(history):
        t = cw.infer(history)[v.tools]
        pair = r.write(net, prefix, probs.joint, t)
        return (*pair, r.bias(main(pair)) @ w)

    before = (*start[0], start[1]["triangle"])
    after = (*end[0], end[1]["triangle"])
    snapshots = [x.clone() for x in prefix.state]
    changes = {}
    visits = torch.zeros_like(before[-1], dtype=torch.long)
    for i, m in product(range(8), range(2)):
        scope = (v.tools[:, None] == i) & (torch.arange(2) == m)
        visits += scope
        history = cw.replace(e, i, m)
        new, undo, redo = rebuild(history), rebuild(e.original), rebuild(history)
        changed = (new[0] != before[0]).any(2)
        if (changed & ~scope).any() or not scope.any():
            raise ArithmeticError("Bad scope")
        row = {"scope": int(scope.sum())}
        for key, a, b, c, d, f in zip(
            (*r.Pair._fields, "score"), before, new, undo, redo, after, strict=True
        ):
            if not (
                cw.b.identical(a, c)
                and cw.b.identical(b, d)
                and cw.b.identical(b[scope], f[scope])
                and cw.b.identical(a[~changed], b[~changed])
            ):
                raise ArithmeticError("Evidence restoration failed")
            row[key] = int(
                (a[scope] != b[scope]).reshape(int(scope.sum()), -1).any(1).sum()
            )
        if row["mass"]:
            raise ArithmeticError("Changed probability on relation update")
        row["answers"] = int(((before[-1] > 0) != (new[-1] > 0)).sum())
        changes[f"{i}-{m}"] = row
    if not (visits == 1).all() or not all(
        cw.b.identical(a, b) for a, b in zip(snapshots, prefix.state, strict=True)
    ):
        raise ArithmeticError("Prefix changed or missing coverage")
    return changes


def run(net, v, prefix, empty, estimate, w):
    e = cw.evidence(v)
    probs = r.transport(estimate)
    start, end = (
        predict(net, v, prefix, empty, probs, estimate, cw.infer(h)[v.tools], w)
        for h in (e.original, e.measured)
    )
    moved = replay(net, v, prefix, e, probs, w["internal"], start, end)
    return probs, e, start, end, moved


def trial(seed, totals, paired):
    cfg, weights, _ = cw.fixture(seed)
    net = cw.Dory(cfg, weights, cw.recurrent)
    train = training(law.scene(seed, 0))
    v = law.scene(seed, 1, ordinary=True)
    histories = tuple(law.evidence(seed, s) for s in (0, 1))
    prefix = {p: r.prepare(net, t) for p, t in v.items()}
    sample = next(iter(v.values()))
    empty = r.prepare(net, sample._replace(x=torch.zeros_like(sample.x)))
    saved = {}
    for arm, t in train.items():
        z = law.fit(t, v, *histories)[4]
        w = heads(net, t, z, empty)
        for p in v:
            a = r.cut(z[p], slice(len(t[p].x), None))
            saved[arm, p] = run(net, v[p], prefix[p], empty, a, w)
    details, bits, labels = {}, {}, {}
    for (arm, p), record in saved.items():
        key = arm + "/" + p
        summary, details[key], bits[key], labels[key] = g.score(v[p], record)
        y = labels[key] > 0
        for name in ("blank", "blankMlp", "signedOnly", "mlp", "uncorrected"):
            bits[key][name] = (record[3][1][name] > 0) == y
        cw.ss.add_counts(totals.setdefault(key, {}), summary)
    shifts = {}

    def compare(tag, a, b):
        if not torch.equal(labels[a], labels[b]):
            raise ArithmeticError("Mismatched test targets")
        shifts[tag] = g.row_bits(bits[a], bits[b])

    for p in v:
        compare(p, "ordinary/" + p, "mixed/" + p)
    for arm in ARMS:
        for a, b in g.CROSS:
            compare(arm + "/" + a + "-" + b, arm + "/" + a, arm + "/" + b)
    cw.ss.add_counts(paired, shifts)
    return {"cells": details, "matched": {k: s["internal"] for k, s in shifts.items()}}


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    totals, paired = {}, {}
    runs = {str(seed): trial(seed, totals, paired) for seed in SEEDS}
    for k, t in totals.items():
        rows = [row["cells"][k] for row in runs.values()]
        t["maxError"] = max(row["maxError"] for row in rows)
        for tag in ("strictPass", "otherControlsPass"):
            t[tag] = all(row[tag] for row in rows)
        m = t["measures"]
        t["residualPass"] = all(
            g.higher(m["internal"], m[ctrl]) for ctrl in ("raw", "signedOnly", "blank")
        )
    mixed = {
        p: g.higher(
            totals["mixed/" + p]["measures"]["internal"],
            totals["ordinary/" + p]["measures"]["internal"],
        )
        for p in law.PANELS
    }
    return {
        "cells": totals,
        "seeds": runs,
        "crossings": paired,
        "columns": {
            "metrics": g.PAIR_FIELDS,
            "transitions": g.TRANSITIONS,
            "minima": g.OMIT,
        },
        "mixedPass": mixed,
        "mixedAlwaysBetter": all(mixed.values()),
        **{
            k: all(t[k] for t in totals.values())
            for k in ("strictPass", "otherControlsPass", "residualPass")
        },
    }


if __name__ == "__main__":
    print(cw.ss.display(report()))
