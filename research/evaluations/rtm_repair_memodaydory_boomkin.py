"""BOOMKIN. Attribute revisions separately to the skip and internal reads.

One switch changes the event history of exactly one mode of a single tool.
The mixed-history cases are counterfactual probes, not selectable oracles.
Only the scoring code receives validation labels.
"""

import json
from collections import Counter
from itertools import product
from math import sqrt

import rtm_repair_memodaydory_bowsprit as b
import rtm_repair_memodaydory_cathead as c
import rtm_repair_memodaydory_outrigger as o
import rtm_repair_memodaydory_outrigger_gate as g
import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(1486101, 1486109)


def score_grid(early, late, head):
    cut = early[0].shape[-1]
    if any(
        not torch.allclose(
            z.norm(dim=2), torch.ones_like(z[:, :, 0]), atol=1e-12, rtol=0
        )
        for z in (*early, *late)
    ):
        raise ValueError("Both components must be unit vectors")
    error = 0.0
    observed = {}
    for i, j in product(range(2), repeat=2):
        score = c.join(early[i], late[j]) @ head
        expanded = (early[i] @ head[:cut] + late[j] @ head[cut:]) / sqrt(2)
        error = max(error, c.equal_scores(score, expanded))
        observed[i, j] = score
    a, d, e, both = [observed[index] for index in ((0, 0), (1, 0), (0, 1), (1, 1))]
    interaction = float((a + both - d - e).abs().max())
    if interaction > b.TOL:
        raise ArithmeticError("Unexpected interaction")
    return (a, d, e, both), error, interaction


def patterns(grid, mask):
    a, d, e, joint = [item[mask] > 0 for item in grid]
    moved = joint != a
    left = d != a
    right = e != a
    interaction = joint.int() + a.int() - d.int() - e.int()
    cases = {
        "skipOnly": left & ~right,
        "internalOnly": ~left & right,
        "either": left & right,
        "bothNeeded": ~left & ~right,
    }
    return {
        **{k: int((moved & v).sum()) for k, v in cases.items()},
        "unchanged": int((~moved).sum()),
        "opposedWithoutNetChange": int((~moved & (left | right)).sum()),
        "nonadditiveDecisions": int((interaction != 0).sum()),
    }


def change(before, after, old, new, mask):
    a, bits = before > 0, after > 0
    old = old > 0
    new = new > 0
    if not torch.equal(before[~mask], after[~mask]) or not torch.equal(
        old[~mask], new[~mask]
    ):
        raise ArithmeticError("Unrelated request affected")
    need = old != new
    moved = a != bits
    fixed = (a != new) & (bits == new)
    lost = (a == new) & (bits != new)

    def count(z):
        return int((mask & z).sum())

    return {
        "rows": int(mask.sum()),
        "oldHits": count(a == old),
        "staleHits": count(a == new),
        "newHits": count(bits == new),
        "required": count(need),
        "movedRequired": count(need & moved),
        "unwanted": count(~need & moved),
        "fixed": count(fixed),
        "lost": count(lost),
        "fixedRequired": count(fixed & need),
        "lostRequired": count(lost & need),
    }


def trial(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, recurrent)
    t, v = b.scene(seed, 0), b.scene(seed, 1)
    n = len(t.x)
    x = torch.cat((t.x, v.x))
    clean = net.layer(x, 0)
    q = g.fit(x, t.forced, t.tools)[0]
    q0 = g.fit(clean, t.forced, t.tools)[0]
    roles = b.roles(t.events, t.tools)
    slots = o.write(t.x, q[:n], roles)
    hidden, design = c.mix(net, slots)
    pre = o.crossed(slots)
    post = o.crossed(hidden)
    output = c.join(pre, o.before(clean[:n], q0[:n], roles))
    target = t.forced.gather(1, t.role)
    head = b.train_read(design, target)
    simple = b.train_read(pre, target)
    layer = b.train_read(post, target)
    correction = b.train_read(output, target)

    def replay(events):
        r = b.roles(events, v.tools)
        slots = o.write(v.x, q[n:], r)
        h, _ = c.mix(net, slots)
        left = o.crossed(slots)
        right = o.crossed(h)
        unedited = o.before(clean[n:], q0[n:], r)
        return (
            slots,
            h,
            left,
            right,
            c.join(left, unedited) @ correction,
            left @ simple,
            right @ layer,
            c.join(left, right) @ head,
        )

    states = [
        replay(b.revise(v.events) if changed else v.events)
        for changed in (False, True, False, True)
    ]
    old, new, undo, redo = states
    mask = (v.tools[:, None] == 0) & (torch.arange(2) == 0)
    for z, u, r, s in zip(old, new, undo, redo, strict=True):
        if not (
            b.identical(z, r) and b.identical(u, s) and b.identical(z[~mask], u[~mask])
        ):
            raise ArithmeticError("Revision escaped scope or failed to restore")
        if z.ndim == 4 and not b.identical(z[:, :, :-1], u[:, :, :-1]):
            raise ArithmeticError("Suffix edit changed an earlier state")
    grid, expansion, interaction = score_grid((old[2], new[2]), (old[3], new[3]), head)
    if not (b.identical(old[-1], grid[0]) and b.identical(new[-1], grid[-1])):
        raise ArithmeticError("Factorial replay changed endpoint")
    paths = {
        "skipUpdate": (grid[0], grid[1]),
        "internalUpdate": (grid[0], grid[2]),
        "both": (grid[0], grid[3]),
        "output": (old[4], new[4]),
        "direct": (old[5], new[5]),
        "onlyLayer": (old[6], new[6]),
    }

    truth = v.forced.gather(1, v.role)
    after = v.forced.gather(1, torch.where(mask, 1 - v.role, v.role))
    metrics = {k: change(a, z, truth, after, mask) for k, (a, z) in paths.items()}
    slices = {
        "all": mask,
        "required": mask & (truth != after),
        "same": mask & (truth == after),
    }
    causes = {k: patterns(grid, m) for k, m in slices.items()}
    return {
        "metrics": metrics,
        "causes": causes,
        "expansion": expansion,
        "interaction": interaction,
        "restored": True,
        "moreThanDirect": metrics["both"]["newHits"] > metrics["direct"]["newHits"],
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = {str(seed): trial(seed) for seed in SEEDS}
    groups = {"metrics": {}, "causes": {}}
    for case in seeds.values():
        for group, items in groups.items():
            for key, values in case[group].items():
                items.setdefault(key, Counter()).update(values)
    return {
        "seeds": seeds,
        **groups,
        "maxExpansionError": max(d["expansion"] for d in seeds.values()),
        "maxInteraction": max(d["interaction"] for d in seeds.values()),
        "passAgainstDirect": all(d["moreThanDirect"] for d in seeds.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
