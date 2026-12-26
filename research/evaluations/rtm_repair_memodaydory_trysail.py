"""TRYSAIL. Estimate the value of a contextual read on disjoint calibration tools."""

from itertools import product
from types import SimpleNamespace

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_gunport as gun
import rtm_repair_memodaydory_gunport_read as rd
import rtm_repair_memodaydory_sternpost as sp
import torch

SEEDS = range(1524101, 1524109)
CONTROLS = ("full", "common", "joint", "g_mlpDirect")


def base(q):
    return rd.j.direct(q.mass[:, 0], q.table)


def group(s, table):
    return 2 * (table[:, :, 1] == table[:, :, 2]).long() + (s.abs() <= 0.25).long()


def mix(s, z, a):
    return s + a * (z - s)


def slope(s, z, y):
    delta = z - s
    return ((delta * (y - s)).sum() / (1 + delta.square().sum())).clamp(0, 1)


def calibrate(rows):
    s, zones, y = (torch.cat([row[i] for row in rows]) for i in range(3))
    scores = {}
    for k in rows[0][3]:
        z = torch.cat([row[3][k] for row in rows])
        scores[k] = (
            slope(s, z, y),
            torch.stack(
                [
                    slope(s[mask], z[mask], y[mask])
                    for mask in (zones == i for i in range(4))
                ]
            ),
        )
    return scores


def calibration(net, scenes, empty, estimates, weights):
    rows = []
    for name, v in scenes.items():
        e = cw.evidence(v)
        p = r.prepare(net, v)
        est = estimates[name]
        probs = r.transport(est)
        for history in (e.original, e.measured):
            table = cw.infer(history)[v.tools]
            q, z, _ = sp.predict(net, v, p, empty, probs, est, table, weights)
            s = base(q)
            rows.append((s, group(s, table), cw.target(v.forced, table), z))
    return calibrate(rows)


def selected(net, prefix, mass, table, w, s, a):
    """Compute the adapted slot and last position only for active rows."""
    keep = a > 0
    out = s.clone()
    if keep.any():
        state = r.cache.Cache(*(b[keep.flatten()] for b in prefix.state))
        x = cw.memory(mass, table)[keep]
        z = sp.slot(x, w)
        h = r.cache.finish(net, state, z)
        out[keep] = mix(s[keep], sp.value(z, h - z, w), a[keep])
    return out


def endpoint(net, v, prefix, empty, probs, estimate, table, weights, gates):
    q, z, err = sp.predict(net, v, prefix, empty, probs, estimate, table, weights)
    s = base(q)
    if not torch.equal(s, z["joint"]):
        raise ArithmeticError("Base mismatch")
    idx = group(s, table)
    a = gates["internal"][1][idx]
    pred = {k: y for k, y in z.items() if k not in ("internal", "triangle")}
    pred["full"] = z["internal"]
    for k, y in z.items():
        if k == "triangle":
            continue
        common, alpha = gates[k]
        pred["common" if k == "internal" else "c_" + k] = mix(s, y, common)
        pred["internal" if k == "internal" else "g_" + k] = mix(s, y, alpha[idx])
    pred["triangle"] = mix(s, z["triangle"], a)
    sparse = selected(net, prefix, probs.joint, table, weights[1]["internal"], s, a)
    err = max(
        err,
        cw.c.equal_scores(pred["internal"], pred["triangle"]),
        cw.c.equal_scores(pred["internal"], sparse),
    )
    if not torch.equal(sparse[a == 0], s[a == 0]):
        raise ArithmeticError("Inactive rows affected")
    return q, pred, err


def replay(net, v, prefix, e, probs, w, alpha, start, end):
    def rebuild(history):
        t = cw.infer(history)[v.tools]
        pair = sp.adapted(net, prefix, probs.joint, t, w)
        s = base(pair)
        return (*pair, mix(s, sp.read(pair, w), alpha[group(s, t)]))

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


def run(net, v, empty, estimate, weights, gates):
    e = cw.evidence(v)
    prefix = r.prepare(net, v)
    probs = r.transport(estimate)
    start, end = (
        endpoint(
            net, v, prefix, empty, probs, estimate, cw.infer(h)[v.tools], weights, gates
        )
        for h in (e.original, e.measured)
    )
    alpha = gates["internal"][1]
    moves = replay(net, v, prefix, e, probs, weights[1]["internal"], alpha, start, end)
    return probs, e, start, end, moves


def train_maps(scenes, history):
    oof, groups, tables, theta = law._train(scenes)
    items = {}
    left = 0
    for k in law.PANELS:
        t = scenes[k]
        rows = slice(left, left + len(t.x))
        left = rows.stop
        items[k] = law._estimate(
            oof.hard_logits[rows],
            oof.logits[rows],
            tables[groups[rows]],
            t.tools,
            history[k],
        )[4]
    return items, theta, tables[-1]


def held(scenes, history, theta, table):
    return {
        k: law._validation(t.x, t.tools, history[k], theta, table)[4]
        for k, t in scenes.items()
    }


def diagnostics(gates, records):
    saved = {k: [float(a), b.tolist()] for k, (a, b) in gates.items()}
    counts = {}
    for k, record in records.items():
        counts[k] = {}
        for tag, t in zip(("before", "after"), record[2:4], strict=True):
            q, pred, _ = t
            s = base(q)
            ix = group(s, q.table)
            active = gates["internal"][1][ix] > 0
            counts[k][tag] = {
                "zones": torch.bincount(ix.flatten(), minlength=4).tolist(),
                "active": int(active.sum()),
                "rows": s.numel(),
                "changed": int(((pred["internal"] > 0) != (s > 0)).sum()),
            }
    return {"gates": saved, "counts": counts}


def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    train = law.scene(seed, 0, ordinary=True)
    v0 = next(iter(train.values()))
    empty = r.prepare(net, SimpleNamespace(x=torch.zeros_like(v0.x)))
    estimates, theta, table = train_maps(train, law.evidence(seed, 0))
    batches, y = rd.training(net, train, estimates, empty)
    prefixes = []
    for v in train.values():
        prefixes.extend([r.prepare(net, v)] * 2)
    if not all(
        torch.equal(b.clean, p.clean) for b, p in zip(batches, prefixes, strict=True)
    ):
        raise ArithmeticError("Mismatched training inputs")
    weights, _ = sp.heads(net, prefixes, batches, y)
    other = seed + 10000000
    aux = law.scene(other, 0, ordinary=True)
    est = held(aux, law.evidence(other, 0), theta, table)
    gates = calibration(net, aux, empty, est, weights)
    # Generate held-out requests only after the adapter and gates are frozen.
    valid = law.scene(seed, 1, ordinary=True)
    est = held(valid, law.evidence(seed, 1), theta, table)
    records = {k: run(net, v, empty, est[k], weights, gates) for k, v in valid.items()}
    return valid, records, diagnostics(gates, records)


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return gun.evaluate(SEEDS, trial, CONTROLS)


if __name__ == "__main__":
    print(cw.ss.display(report()))
