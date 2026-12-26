"""JACKSTAY. Matched distance, coupled input errors and evidence revision.

Use exactly the same fitted marginals for internal and direct paths.
"""

from itertools import product

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_jackstay_law as law
import torch

FOCAL = ("internal", "factorInternal", "joint", "product")


def representations(net, x, estimate, table):
    clean = net.layer(x, 0)[:, None, -1].expand(-1, 2, -1)
    code = cw.memory(estimate.joint, table)
    other = cw.memory(estimate.product, table)
    h = cw.layer(net, x, code)
    return h, {
        "internal": h[:, :, -1],
        "factorInternal": cw.layer(net, x, other)[:, :, -1],
        "pre": code,
        "factorPre": other,
        "output": clean + code,
        "factorOutput": clean + other,
        "clean": clean,
    }


def heads(net, train, estimates):
    designs, labels = [], []
    for panel in law.PANELS:
        t = train[panel]
        e = cw.evidence(t)
        laws = law.Estimate(*(z[: len(t.x)] for z in estimates[panel]))
        for history in (e.original, e.measured):
            table = cw.infer(history)[t.tools]
            _, design = representations(net, t.x, laws, table)
            labels.append(cw.target(t.forced, table))
            designs.append(design)
    y = torch.cat(labels)
    return {
        k: cw.b.train_read(cw.feature(torch.cat([r[k] for r in designs])), y)
        for k in designs[0]
    }


def direct(mass, table):
    score = (mass[:, None, :] * table).sum(2)
    return score.masked_fill(score.abs() <= 1e-12, 0)


def predict(net, triangle, x, estimate, table, w):
    h, design = representations(net, x, estimate, table)
    pred = {k: cw.feature(z) @ w[k] for k, z in design.items()}
    code = design["pre"]
    reverse = cw.memory(estimate.joint, -table)
    for k, value in (
        ("removed", design["clean"]),
        ("reversed", cw.layer(net, x, reverse)[:, :, -1]),
        ("triangle", cw.layer(triangle, x, code)[:, :, -1]),
    ):
        pred[k] = cw.feature(value) @ w["internal"]
    pred["binary"] = cw.target(estimate.hard, table)
    pred["softBinary"] = cw.target(estimate.soft, table)
    for k, mass in (
        ("joint", estimate.joint),
        ("product", estimate.product),
        ("hardLogit", cw.probabilities(estimate.hard)),
        ("softLogit", cw.probabilities(estimate.soft)),
    ):
        pred[k] = direct(mass, table)
    if not all(
        s.shape == table.shape[:2] and s.isfinite().all() for s in pred.values()
    ):
        raise ArithmeticError("Bad scores")
    error = cw.c.equal_scores(pred["internal"], pred["triangle"])
    return (table, code, h, pred["internal"]), pred, error


def replay(net, v, events, probs, head, base, final):
    """Rebuild from one changed history and compare exact bits."""

    def run(history):
        stored = cw.infer(history)[v.tools]
        code = cw.memory(probs, stored)
        h = cw.layer(net, v.x, code)
        return stored, code, h, cw.feature(h[:, :, -1]) @ head

    visits = torch.zeros_like(base[-1], dtype=torch.long)
    changes = {}
    for tool, mode in product(range(8), range(2)):
        scope = (v.tools[:, None] == tool) & (torch.arange(2) == mode)
        visits += scope
        revised = cw.replace(events, tool, mode)
        new, undo, again = run(revised), run(events.original), run(revised)
        active = (base[0] != new[0]).any(2)
        update = {"scope": int(scope.sum())}
        for key, a, z, r, d, f in zip(
            ("tables", "writes", "states", "scores"),
            base,
            new,
            undo,
            again,
            final,
            strict=True,
        ):
            if not (
                cw.b.identical(a, r)
                and cw.b.identical(z, d)
                and cw.b.identical(a[~scope], z[~scope])
                and cw.b.identical(a[~active], z[~active])
                and cw.b.identical(z[scope], f[scope])
            ):
                raise ArithmeticError("History leaked or failed to replay")
            if key == "states" and not cw.b.identical(a[:, :, :-1], z[:, :, :-1]):
                raise ArithmeticError("Causal prefix changed")
            update[key] = int(
                (a[scope] != z[scope]).reshape(int(scope.sum()), -1).any(1).sum()
            )
        changes[f"{tool}-{mode}"] = update
    if not torch.all(visits == 1):
        raise ArithmeticError("Incomplete history checks")
    return changes


def losses(row):
    missed = row["required"] - row["movedRequired"]
    base = row["rows"] - row["newHits"] + row["unwanted"]
    if row["staleHits"] + row["fixed"] - row["lost"] != row["newHits"]:
        raise ArithmeticError("Inconsistent correction counts")
    return {"missed": missed, "cost1": base + missed, "cost4": base + 4 * missed}


def calibration(estimate, forced):
    target = cw.setting(forced)
    disagreement = (estimate.hard > 0) != (forced > 0)
    out = {
        "n": len(target),
        "positive": int((target == 3).sum()),
        "bothWrong": int(disagreement.all(1).sum()),
        "leftWrong": int(disagreement[:, 0].sum()),
        "rightWrong": int(disagreement[:, 1].sum()),
    }
    for name, mass in (("joint", estimate.joint), ("product", estimate.product)):
        out[name] = float((mass[:, 3] - (target == 3).double()).square().sum())
    return out


def contrast(a, b):
    """Paired correct masks from two conditions of the same situations."""
    if a.dtype != torch.bool or a.shape != b.shape or b.dtype != torch.bool:
        raise ValueError("Unpaired rows")
    return {
        "fixed": int((~a & b).sum()),
        "lost": int((a & ~b).sum()),
        "both": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
    }


def compare(v, estimate, events, start, end, replayed):
    truth = events.truth[v.tools]
    original = start[0][0]
    if not torch.equal(truth, end[0][0]) or not torch.equal(
        original[:, :, :3], truth[:, :, :3]
    ):
        raise ArithmeticError("Relation not identified")
    compared = cw.compare(v, start[1], end[1], original, truth)
    # Retain overall transitions for every control and finer subgroups
    # for internal/direct joint versus matched product.
    changes = compared.pop("changes")
    overall = changes.pop("all")
    for row in overall.values():
        row.update(losses(row))
    compared["transitions"] = overall
    compared["breakdown"] = {
        k: {m: row[m] for m in FOCAL}
        for k, row in changes.items()
        if k not in ("short", "long")
    }
    compared["calibration"] = calibration(estimate, v.forced)
    compared["maxError"] = max(start[2], end[2])
    compared["replay"] = replayed
    actual = cw.target(v.forced, truth) > 0
    return compared, {k: (end[1][k] > 0) == actual for k in FOCAL}


def trial(seed, law_module=law):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    triangle = cw.Dory(cfg, w, cw.parallel)
    t, v = (law_module.scene(seed, i) for i in range(2))
    estimates = law_module.fit(t, v)
    read = heads(net, t, estimates)
    saved = {}
    for p in law.PANELS:
        scene = v[p]
        e = cw.evidence(scene)
        estimate = law.Estimate(*(a[len(t[p].x) :] for a in estimates[p]))
        initial, final = (
            predict(
                net, triangle, scene.x, estimate, cw.infer(history)[scene.tools], read
            )
            for history in (e.original, e.measured)
        )
        updates = replay(
            net, scene, e, estimate.joint, read["internal"], initial[0], final[0]
        )
        saved[p] = (estimate, e, initial, final, updates)

    # Only now reveal the validation responses and the simulator tables.
    panels, masks = {}, {}
    for p in law.PANELS:
        panels[p], masks[p] = compare(v[p], *saved[p])
    crossings = {}
    for a, b in (
        ("shortIndependent", "longIndependent"),
        ("shortShared", "longShared"),
        ("shortIndependent", "shortShared"),
        ("longIndependent", "longShared"),
    ):
        if not (
            torch.equal(v[a].forced, v[b].forced)
            and torch.equal(saved[a][1].truth, saved[b][1].truth)
        ):
            raise ArithmeticError("Not a matched design")
        crossings[a + "To" + b] = {
            k: {
                "answers": contrast(left, masks[b][k]),
                "pairs": contrast(left.all(1), masks[b][k].all(1)),
            }
            for k, left in masks[a].items()
        }
    return {"panels": panels, "crossings": crossings}


def pool(rows):
    result = {}
    for row in rows:
        for key in ("before", "measures", "transitions", "breakdown", "wins"):
            cw.ss.add_counts(result.setdefault(key, {}), row[key])
        for changes in row["replay"].values():
            cw.ss.add_counts(result.setdefault("moved", {}), changes)
    sums = {k: sum(r["calibration"][k] for r in rows) for k in rows[0]["calibration"]}
    brier = {k: sums.pop(k) / sums["n"] for k in ("joint", "product")}
    scores = result["measures"]
    return {
        **result,
        "errors": sums,
        "brier11": brier,
        "jointPass": brier["joint"] < brier["product"]
        and all(
            scores["internal"][k] > scores["factorInternal"][k]
            for k in ("hits", "pairs")
        ),
        "strictPass": all(r["strictPass"] for r in rows),
        "otherControlsPass": all(r["otherControlsPass"] for r in rows),
        "maxError": max(r["maxError"] for r in rows),
    }


@torch.no_grad()
def report(seeds=law.SEEDS, law_module=law):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    details = {str(seed): trial(seed, law_module) for seed in seeds}
    panels = {
        p: pool([row["panels"][p] for row in details.values()]) for p in law.PANELS
    }
    crossings = {}
    for row in details.values():
        cw.ss.add_counts(crossings, row["crossings"])
    return {
        "panels": panels,
        "crossings": crossings,
        "seeds": details,
        "strictPass": all(p["strictPass"] for p in panels.values()),
        "otherControlsPass": all(p["otherControlsPass"] for p in panels.values()),
    }


if __name__ == "__main__":
    print(cw.ss.display(report()))
