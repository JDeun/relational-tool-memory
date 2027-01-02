"""STAYSAIL. Learn paired source locations under varying gaps and distractors.

All fitted components see training responses only. A tool history chooses
a source for one request. Position metadata is reserved for diagnostics.
"""

import json
from collections import Counter
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_boomkin as bo
import rtm_repair_memodaydory_bowsprit as b
import rtm_repair_memodaydory_cathead as c
import rtm_repair_memodaydory_outrigger as o
import rtm_repair_memodaydory_staysail_gate as g
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(1491101, 1491109)
NAMES = ("same", "long")


class Scene(NamedTuple):
    x: torch.Tensor
    tools: torch.Tensor
    events: tuple
    forced: torch.Tensor
    role: torch.Tensor
    correction: torch.Tensor
    order: torch.Tensor
    marker: torch.Tensor
    value: torch.Tensor
    edit: torch.Tensor
    gap: torch.Tensor


def layout(gap, reverse, decoy, slack):
    """Three complete blocks, then an instruction, then unused space."""
    if not 1 <= gap <= 4 or reverse not in (0, 1) or decoy not in (0, 1, 2):
        raise ValueError("Invalid gap, order or distractor")
    if len(slack) != 5 or min(slack) < 0 or sum(slack) != 18 - 3 * (gap + 1):
        raise ValueError("Invalid slack for nineteen observable tokens")
    order = [reverse, 1 - reverse]
    order.insert(decoy, 2)
    start = [-1] * 3
    idx = 0
    for i, source in enumerate(order):
        idx += slack[i]
        start[source] = idx
        idx += 1 + gap
    return start, idx + slack[3]


def scene(seed, split):
    rng = torch.Generator().manual_seed(1000 * seed + 73 + split)

    def noise(*shape):
        return torch.randn(*shape, dtype=b.DTYPE, generator=rng)

    factors = list(product(range(8), (-1, 1), (-1, 1), range(4), range(2)))
    tools, left, right, edit, _ = torch.tensor(factors).T
    rows = torch.arange(len(factors))
    order = ((noise(len(rows) // 2) > 0).long()[:, None] ^ torch.arange(2)).flatten()
    gaps = 1 + tools % 2 + 2 * ((tools >= 4) & bool(split)).long()
    marker = []
    target = []
    for gap, reverse in zip(gaps.tolist(), order.tolist(), strict=True):
        decoy = int(torch.randint(3, (), generator=rng))
        extra = torch.randint(5, (18 - 3 * (gap + 1),), generator=rng)
        slack = torch.bincount(extra, minlength=5).tolist()
        starts, action = layout(gap, reverse, decoy, slack)
        marker.append(starts)
        target.append(action)
    marker = torch.tensor(marker)
    target = torch.tensor(target)
    value = marker + gaps[:, None]
    x = 0.13 * noise(8, 1, 8)[tools] + 0.16 * noise(len(rows), 20, 8)
    x[rows, marker[:, 0], 0] += 1.8
    x[rows, marker[:, 1], 1] += 1.8
    x[rows, marker[:, 2], :2] -= 1.2
    nuisance = (noise(len(rows) // 2) > 0).repeat_interleave(2).long() * 2 - 1
    for col, bit in enumerate((left, right, nuisance)):
        x[rows, value[:, col], 2] += bit
        x[rows, value[:, col], 3] += 1.5
    x[rows, target, 4 + edit] += 1.9
    orientation = (noise(8) > 0).long()
    roles = torch.stack((orientation, 1 - orientation), 1)
    events = tuple(
        tuple(b.history(role, i % 2) for role in pair)
        for i, pair in enumerate(roles.tolist())
    )
    forced = torch.tensor(
        [b.responses(u, v, e) for _, u, v, e, _ in factors], dtype=b.DTYPE
    )
    if not torch.equal(b.roles(events, tools), roles[tools]):
        raise ArithmeticError("Unresolved simulated history")
    return Scene(
        x, tools, events, forced, roles[tools], edit, order, marker, value, target, gaps
    )


def select(value, roles):
    return value.gather(1, roles[:, :, None].expand(-1, -1, value.size(-1)))


def write(net, x, value, edit):
    slots = x[:, None].expand(-1, 2, -1, -1).clone()
    slots[:, :, -1] = value
    h = net.layer(slots.flatten(0, 1), 0).reshape_as(slots)
    return slots, h, o.design(value, edit), o.design(h[:, :, -1], edit)


def location(fit, v, n):
    marker = fit.marker_pos[n:]
    value = fit.value_pos[n:]
    here = marker == v.marker[:, :2]
    there = value == v.value[:, :2]
    correct = here & there
    hit = fit.edit_pos[n:] == v.edit
    out = {}
    for key, mask in zip(NAMES, (v.gap <= 2, v.gap > 2), strict=True):
        out[key] = {
            "rows": int(mask.sum()),
            "marker": int(here[mask].sum()),
            "value": int(there[mask].sum()),
            "joint": int(correct[mask].sum()),
            "edit": int(hit[mask].sum()),
            "bothAndEdit": int((correct.all(1) & hit & mask).sum()),
            "decoy": int((value == v.value[:, 2:])[mask].sum()),
        }
    return out


def replacement(events, tool, mode):
    alternatives = list(events)
    pair = list(events[tool])
    pair[mode] = pair[1 - mode]
    alternatives[tool] = tuple(pair)
    return tuple(alternatives)


def replay(net, v, values, edit, other, heads, expected):
    def run(events):
        roles = b.roles(events, v.tools)
        slots, hidden, left, right = write(net, v.x, select(values, roles), edit)
        output = c.join(left, select(other, roles))
        return (
            slots,
            hidden,
            left,
            right,
            c.join(left, right) @ heads["internal"],
            left @ heads["embedding_ridge"],
            right @ heads["onlyLayer"],
            output @ heads["output"],
        )

    old = run(v.events)
    names = ("internal", "embedding_ridge", "onlyLayer", "output")
    delta = max(c.equal_scores(old[4 + i], expected[k]) for i, k in enumerate(names))
    truth = v.forced.gather(1, v.role)
    cases = {}
    for tool, mode in product(range(8), range(2)):
        rev = replacement(v.events, tool, mode)
        mask = (v.tools[:, None] == tool) & (torch.arange(2) == mode)
        new = run(rev)
        undo = run(v.events)
        redo = run(rev)
        for z, u, r, s in zip(old, new, undo, redo, strict=True):
            if not (
                b.identical(z, r)
                and b.identical(u, s)
                and b.identical(z[~mask], u[~mask])
            ):
                raise ArithmeticError("Revision escaped scope or failed to restore")
            if z.ndim == 4 and not b.identical(z[:, :, :-1], u[:, :, :-1]):
                raise ArithmeticError("Suffix edit changed an earlier state")
        grid, err, inter = bo.score_grid(
            (old[2], new[2]), (old[3], new[3]), heads["internal"]
        )
        if not (b.identical(grid[0], old[4]) and b.identical(grid[-1], new[4])):
            raise ArithmeticError("Readout differs")
        after = v.forced.gather(1, torch.where(mask, 1 - v.role, v.role))
        paths = {k: (old[i + 4], new[i + 4]) for i, k in enumerate(names)}
        paths.update(
            {"skipUpdate": (grid[0], grid[1]), "internalUpdate": (grid[0], grid[2])}
        )
        changes = {
            k: bo.change(z, u, truth, after, mask) for k, (z, u) in paths.items()
        }
        moved = {
            name: int(
                (old[i][mask] != new[i][mask]).reshape(int(mask.sum()), -1).any(1).sum()
            )
            for name, i in (("slots", 0), ("hidden", 1), ("scores", 4))
        }
        cases[f"{tool}-{mode}"] = {
            "gap": int(v.gap[v.tools == tool][0]),
            "changes": changes,
            "all": bo.patterns(grid, mask),
            "necessary": bo.patterns(grid, mask & (after != truth)),
            "moved": moved,
            "maxInteraction": inter,
            "maxExpansion": err,
        }
    return {"cases": cases, "batchError": delta, "restored": True}


def trial(seed, selector=g.fit):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    direct = Dory(cfg, w, parallel)
    t, v = scene(seed, 0), scene(seed, 1)
    n = len(t.x)
    x = torch.cat((t.x, v.x))
    clean = net.layer(x, 0)
    roles = torch.cat((b.roles(t.events, t.tools), b.roles(v.events, v.tools)))
    target = t.forced.gather(1, t.role)
    scores = {}
    heads = {}
    fits = {}

    def read(key, design):
        heads[key] = b.train_read(design[:n], target)
        scores[key] = design[n:] @ heads[key]

    for key, h in (("embedding", x), ("l0", clean)):
        fit = selector(h, t.forced, t.tools)
        fits[key] = fit
        scores[key + "_direct"] = fit.logits[n:].gather(1, roles[n:])
        scores[key + "_binary"] = fit.hard_logits[n:].gather(1, roles[n:])
        rows = torch.arange(len(h))
        for name, values, edits in (
            ("ridge", fit.value, fit.edit),
            ("hardRidge", h[rows[:, None], fit.value_pos], h[rows, fit.edit_pos]),
        ):
            feat = o.design(select(values, roles), edits[:, None].expand(-1, 2, -1))
            read(key + "_" + name, feat)

    emb = fits["embedding"]
    est = fits["l0"]
    edit = emb.edit[:, None].expand(-1, 2, -1)
    values = select(emb.value, roles)
    _, _, left, right = write(net, x, values, edit)
    other = o.design(est.value, est.edit[:, None].expand(-1, 2, -1))
    read("internal", c.join(left, right))
    read("onlyLayer", right)
    read("output", c.join(left, select(other, roles)))
    read(
        "outputClean",
        c.join(left, o.design(clean[:, None, -1].expand(-1, 2, -1), edit)),
    )
    _, _, early, late = write(direct, x[n:], values[n:], edit[n:])
    scores["triangle"] = c.join(early, late) @ heads["internal"]
    triangle = c.equal_scores(scores["internal"], scores["triangle"])
    for key, val in (
        ("removed", x[:, None, -1].expand(-1, 2, -1)),
        ("mean", emb.value.mean(1, keepdim=True).expand(-1, 2, -1)),
        ("opposite", select(emb.value, 1 - roles)),
    ):
        _, _, before, after = write(net, x, val, edit)
        design = c.join(before, after)
        scores[key + "_fixed"] = design[n:] @ heads["internal"]
        read(key + "_refit", design)
    # All heads and predictions fixed before scoring.
    y = v.forced.gather(1, v.role)
    if any(not z.isfinite().all() or z.shape != y.shape for z in scores.values()):
        raise ArithmeticError("Invalid score")
    original = scores["internal"] > 0
    metrics = {key: b.metric(z > 0, y) for key, z in scores.items()}
    comps = {
        k: b.compare(original, z > 0, y, v.correction, v.order)
        for k, z in scores.items()
        if k != "internal"
    }
    wins = {
        k: all(metrics["internal"][m] > metrics[k][m] for m in b.METRICS)
        and row["minSituation"] > 0
        and row["minTool"] > 0
        for k, row in comps.items()
    }
    groups = {
        "same": v.gap <= 2,
        "long": v.gap > 2,
        **{f"gap{i}": v.gap == i for i in range(1, 5)},
        **{f"edit{i}": v.correction == i for i in range(4)},
    }
    by_group = {
        k: {name: b.metric(z[m] > 0, y[m]) for name, z in scores.items()}
        for k, m in groups.items()
    }
    diagnostics = {k: location(f, v, n) for k, f in fits.items()}
    replayed = replay(net, v, emb.value[n:], edit[n:], other[n:], heads, scores)
    return {
        "measures": metrics,
        "comparisons": comps,
        "byGroup": by_group,
        "location": diagnostics,
        "strictPass": all(wins.values()),
        "otherControlsPass": all(ok for k, ok in wins.items() if k != "triangle"),
        "wins": wins,
        "triangle": triangle,
        "replay": replayed,
    }


def add_counts(dest, record):
    for key, item in record.items():
        if isinstance(item, dict):
            add_counts(dest.setdefault(key, {}), item)
        elif isinstance(item, int):
            dest[key] = dest.get(key, 0) + int(item)
        else:
            raise TypeError("Only integer counts can be pooled")


def summarize(seeds):
    total = {}
    errors = Counter()
    for row in seeds.values():
        for name in ("measures", "byGroup", "location", "wins"):
            add_counts(total.setdefault(name, {}), row[name])
        replayed = row["replay"]
        errors["batch"] = max(errors["batch"], replayed["batchError"])
        errors["triangle"] = max(errors["triangle"], row["triangle"])
        if not replayed["restored"] or len(replayed["cases"]) != 16:
            raise ArithmeticError("Missing replay")
        for case in replayed["cases"].values():
            for e in ("maxInteraction", "maxExpansion"):
                errors[e] = max(errors[e], case[e])
            for key in ("all", "same" if case["gap"] <= 2 else "long"):
                edits = total.setdefault("edits", {}).setdefault(key, {})
                add_counts(
                    edits,
                    {k: case[k] for k in ("changes", "moved", "all", "necessary")},
                )
    return {
        **total,
        "seeds": seeds,
        "errors": errors,
        "strictPass": all(r["strictPass"] for r in seeds.values()),
        "otherControlsPass": all(r["otherControlsPass"] for r in seeds.values()),
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return summarize({str(seed): trial(seed) for seed in SEEDS})


def display(report):
    # One line per seed for raw details, readable summary for the totals.
    report = dict(report)
    details = report.pop("seeds")
    header = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    rows = [
        json.dumps({key: item}, sort_keys=True, allow_nan=False)[1:-1]
        for key, item in details.items()
    ]
    return header[:-2] + ',\n  "seeds": {\n    ' + ",\n    ".join(rows) + "\n  }\n}"


if __name__ == "__main__":
    print(display(report()))
