"""CUTWATER. Resolve previously unobserved settings, not a swap of two roles.

The fourth setting is measured on the synthetic tool. Provisional truth
means the action prescribed by the provisional table. Both before and
after scores are evaluated against the same, confirmed outcome.
"""

from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_boomkin as bo
import rtm_repair_memodaydory_bowsprit as b
import rtm_repair_memodaydory_bridle as br
import rtm_repair_memodaydory_cathead as c
import rtm_repair_memodaydory_staysail as ss
import rtm_repair_memodaydory_staysail_gate as g
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(1494101, 1494109)


class Evidence(NamedTuple):
    original: tuple
    measured: tuple
    truth: torch.Tensor


def record(base, change, inverted):
    actual = (*base[:3], base[3] ^ int(change))
    original = br.intervene(actual, 0, 1, inverted, (0, 1, 2))
    extra = br.intervene(actual, 0, 1, inverted, (3,))
    ref = br.calibrate(inverted)
    return (original, ref), (original + extra, ref), actual


def evidence(scene):
    original, measured, tables = [], [], []
    for tool in range(8):
        role = int(scene.role[scene.tools == tool][0, 1])
        base = (br.XOR, (br.A, br.B)[role])
        change = (tool // 2) % 2
        rows = [record(base[m], m == change, tool % 2) for m in (0, 1)]
        a, z, t = zip(*rows, strict=True)
        original.append(a)
        measured.append(z)
        tables.append(t)
    return Evidence(
        tuple(original), tuple(measured), torch.tensor(tables, dtype=b.DTYPE) * 2 - 1
    )


def infer(events):
    def get(item):
        relation = br.infer(*item)
        if relation is None:
            raise ArithmeticError("Ambiguous history")
        return [relation.predict(i) for i in range(4)]

    return (
        2
        * torch.tensor([[get(item) for item in pair] for pair in events], dtype=b.DTYPE)
        - 1
    )


def replace(evidence, tool, mode):
    rows = list(evidence.original)
    pair = list(rows[tool])
    pair[mode] = evidence.measured[tool][mode]
    rows[tool] = tuple(pair)
    return tuple(rows)


def setting(signs):
    return 2 * (signs[:, 0] > 0).long() + (signs[:, 1] > 0).long()


def target(signs, table):
    idx = setting(signs)
    return table.gather(2, idx[:, None, None].expand(-1, 2, 1)).squeeze(-1)


def probabilities(logits):
    p, q = logits.sigmoid().unbind(1)
    return torch.stack(((1 - p) * (1 - q), (1 - p) * q, p * (1 - q), p * q), 1)


def memory(probs, table):
    mass = probs[:, None, :].expand_as(table)
    return torch.cat((mass, mass * table), 2)


def layer(net, x, slots):
    before = x[:, None].expand(-1, 2, -1, -1).clone()
    before[:, :, -1] = slots
    return net.layer(before.flatten(0, 1), 0).reshape_as(before)


def feature(value):
    return unit(torch.cat((torch.ones_like(value[:, :, :1]), value), 2))


def heads(net, train, e, logits):
    x = torch.cat((train.x, train.x))
    tables = torch.cat((infer(e.original)[train.tools], infer(e.measured)[train.tools]))
    truth = target(train.forced.repeat(2, 1), tables)
    code = memory(probabilities(logits).repeat(2, 1), tables)
    h = layer(net, x, code)
    clean = net.layer(x, 0)[:, None, -1].expand(-1, 2, -1)

    def read(value):
        return b.train_read(feature(value), truth)

    return {
        "internal": read(h[:, :, -1]),
        "pre": read(code),
        "output": read(clean + code),
        "clean": read(clean),
    }


def endpoint(net, triangle, x, logits, hard, table, w):
    probs = probabilities(logits)
    code = memory(probs, table)
    h = layer(net, x, code)
    clean = net.layer(x, 0)[:, None, -1].expand(-1, 2, -1)
    pred = {
        "internal": feature(h[:, :, -1]) @ w["internal"],
        "pre": feature(code) @ w["pre"],
        "output": feature(clean + code) @ w["output"],
        "clean": feature(clean) @ w["clean"],
        "removed": feature(clean) @ w["internal"],
        "reversed": feature(layer(net, x, memory(probs, -table))[:, :, -1])
        @ w["internal"],
        "product": code[:, :, 4:].sum(2),
        "binary": target(logits, table),
        "hardProduct": memory(probabilities(hard), table)[:, :, 4:].sum(2),
        "hardBinary": target(hard, table),
        "triangle": feature(layer(triangle, x, code)[:, :, -1]) @ w["internal"],
    }
    if not all(
        z.shape == table.shape[:2] and z.isfinite().all() for z in pred.values()
    ):
        raise ArithmeticError("Invalid score")
    return code, h, pred, c.equal_scores(pred["internal"], pred["triangle"])


def replay(net, v, e, logits, head, initial, final):
    probs = probabilities(logits)

    def run(events):
        table = infer(events)
        code = memory(probs, table[v.tools])
        h = layer(net, v.x, code)
        score = feature(h[:, :, -1]) @ head
        return code, h, score

    base = run(e.original)
    for observed, expected in zip(
        base, (*initial[:2], initial[2]["internal"]), strict=True
    ):
        if not b.identical(observed, expected):
            raise ArithmeticError("Initial replay failed")
    changes = {}
    touched = torch.zeros_like(base[2], dtype=torch.long)
    for tool, mode in product(range(8), range(2)):
        mask = (v.tools[:, None] == tool) & (torch.arange(2) == mode)
        touched += mask
        revised = replace(e, tool, mode)
        new, undo, again = run(revised), run(e.original), run(revised)
        update = {}
        for name, a, z, r, d, f in zip(
            ("writes", "states", "scores"),
            base,
            new,
            undo,
            again,
            (*final[:2], final[2]["internal"]),
            strict=True,
        ):
            if not (
                b.identical(a, r)
                and b.identical(z, d)
                and b.identical(a[~mask], z[~mask])
                and b.identical(z[mask], f[mask])
            ):
                raise ArithmeticError("Single history replay failed")
            if a.ndim == 4 and not b.identical(a[:, :, :-1], z[:, :, :-1]):
                raise ArithmeticError("Prefix changed")
            update[name] = int(
                (a[mask] != z[mask]).reshape(int(mask.sum()), -1).any(1).sum()
            )
        changes[f"{tool}-{mode}"] = update
    if not torch.all(touched == 1):
        raise ArithmeticError("Missing or repeated intervention")
    return changes


def compare(v, before, after, provisional, confirmed):
    y = target(v.forced, confirmed)
    prior = target(v.forced, provisional)
    changed = provisional[:, :, 3] != confirmed[:, :, 3]
    code = setting(v.forced)[:, None].expand_as(changed)
    if not torch.equal(prior != y, changed & (code == 3)):
        raise ArithmeticError("Correction target outside 11")
    masks = {
        "all": torch.ones_like(changed),
        "revised11": changed & (code == 3),
        "unchanged11": ~changed & (code == 3),
        "outside": code != 3,
        "forced": (v.correction >= 2)[:, None].expand_as(changed),
        "ordinary": (v.correction < 2)[:, None].expand_as(changed),
        "long": (v.gap > 2)[:, None].expand_as(changed),
        "short": (v.gap <= 2)[:, None].expand_as(changed),
        "mode0": torch.arange(2).expand_as(changed) == 0,
        "mode1": torch.arange(2).expand_as(changed) == 1,
        **{f"setting{k:02b}": code == k for k in range(3)},
    }

    def delta(mask):
        only = torch.ones_like(y[mask], dtype=torch.bool)
        return {
            k: bo.change(z[mask], after[k][mask], prior[mask], y[mask], only)
            for k, z in before.items()
        }

    changes = {name: delta(m) for name, m in masks.items()}
    metrics = {k: b.metric(z > 0, y) for k, z in after.items()}
    base = {k: b.metric(z > 0, y) for k, z in before.items()}
    comps = {
        k: b.compare(after["internal"] > 0, z > 0, y, v.correction, v.order)
        for k, z in after.items()
        if k != "internal"
    }
    wins = {
        k: all(metrics["internal"][m] > metrics[k][m] for m in b.METRICS)
        and row["minTool"] > 0
        and row["minSituation"] > 0
        for k, row in comps.items()
    }
    return {
        "measures": metrics,
        "before": base,
        "changes": changes,
        "comparisons": comps,
        "wins": wins,
        "strictPass": all(wins.values()),
        "otherControlsPass": all(ok for k, ok in wins.items() if k != "triangle"),
    }


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    triangle = Dory(cfg, w, parallel)
    t, v = ss.scene(seed, 0), ss.scene(seed, 1)
    n = len(t.x)
    fit = g.fit(torch.cat((t.x, v.x)), t.forced, t.tools)
    read = heads(net, t, evidence(t), fit.logits[:n])
    e = evidence(v)
    original = infer(e.original)
    confirmed = infer(e.measured)
    logits, hard = fit.logits[n:], fit.hard_logits[n:]
    initial = endpoint(net, triangle, v.x, logits, hard, original[v.tools], read)
    final = endpoint(net, triangle, v.x, logits, hard, confirmed[v.tools], read)
    restored = replay(net, v, e, logits, read["internal"], initial, final)
    # Reveal true validation tables and outcomes for scoring only.
    if not torch.equal(confirmed, e.truth) or not torch.equal(
        original[:, :, :3], confirmed[:, :, :3]
    ):
        raise ArithmeticError("Intervention did not identify the relation")
    result = compare(v, initial[2], final[2], original[v.tools], e.truth[v.tools])
    result.update(replay=restored, maxError=max(initial[3], final[3]), restored=True)
    return result


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = {str(seed): trial(seed) for seed in SEEDS}
    totals = {}
    for item in rows.values():
        for key in ("measures", "before", "changes", "wins"):
            ss.add_counts(totals.setdefault(key, {}), item[key])
        for updates in item["replay"].values():
            ss.add_counts(totals.setdefault("moved", {}), updates)
    return {
        **totals,
        "seeds": rows,
        "maxError": max(r["maxError"] for r in rows.values()),
        "strictPass": all(r["strictPass"] for r in rows.values()),
        "otherControlsPass": all(r["otherControlsPass"] for r in rows.values()),
    }


if __name__ == "__main__":
    print(ss.display(report()))
