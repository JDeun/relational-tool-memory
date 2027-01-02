"""MERGANSER. Repair an old calibration report and a new tool report together."""

import json
from fractions import Fraction
from typing import NamedTuple

import rtm_repair_memodaydory_nightjar as n
import torch

k, u = n.k, n.u
SEEDS = tuple(range(1845101, 1845105))
TRAIN, TEST = 8, 64
SCENARIOS = {"calibration": (0,), "new": (TRAIN,), "both": (0, TRAIN)}
TOL = 1e-10


def generate(rng, theta, size):
    # Columns 0:5 retain individual votes for A on conflict probes.
    # Column five is a fair common sign; it contains no channel information.
    pi, a, b = [int(8 * t) for t in theta]
    choose_b = torch.randint(8, (size,), generator=rng) >= pi
    trials = torch.randint(8, (size, 5), generator=rng)
    votes = torch.where(choose_b[:, None], trials >= b, trials < a)
    common = torch.randint(2, (size, 1), generator=rng).bool()
    return torch.cat((votes, common), 1), u.SIGNS.T[choose_b.long()]


def records(seed):
    rng = torch.Generator().manual_seed(seed + 400)
    rows, targets = [], []
    for theta in n.GRID:
        past, _ = generate(rng, theta, TRAIN)
        current, y = generate(rng, theta, TEST)
        rows.append(torch.cat((past, current)))
        targets.append(y)
    return torch.stack(rows), torch.cat(targets)


def update(W, old, new):
    """Replace the one changed likelihood in the normalized distribution."""
    if old == new:
        return W
    values = [
        p * sum(n.likelihood(theta, new)) / sum(n.likelihood(theta, old))
        for theta, p in zip(n.GRID, W, strict=True)
    ]
    total = sum(values)
    return tuple(v / total for v in values)


def toggle(rows, where, column=0):
    """Each new tool belongs to a separate scenario with shared calibration."""
    out = rows.clone()
    for first in where:
        stop = None if first == TRAIN else first + 1
        out[:, first:stop, column].logical_not_()
    return out


class Evidence(NamedTuple):
    rows: torch.Tensor
    counts: torch.Tensor
    masses: tuple


def revise(rows, previous=None):
    counts = rows[:, :, :5].sum(-1)
    masses = []
    for j, values in enumerate(counts[:, :TRAIN].tolist()):
        reference = n.calibrate(values)
        if previous is None:
            current = reference
        else:
            current = previous.masses[j]
            for old, new in zip(
                previous.counts[j, :TRAIN].tolist(), values, strict=True
            ):
                if old != new:
                    current = update(current, old, new)
            if current != reference:
                raise ArithmeticError("calibration update failed")
        masses.append(current)
    return Evidence(rows, counts, tuple(masses))


def support(evidence):
    # Evaluate each (calibration environment, count) once per fresh replay.
    # A new tool contributes only its own reports, never another tool's.
    p = tuple(
        n.conditional(*n.predictive(W, i)) for W in evidence.masses for i in n.COUNTS
    )
    current = evidence.counts[:, TRAIN:]
    ids = (6 * torch.arange(len(current))[:, None] + current).flatten()
    return p, ids


class Replay(NamedTuple):
    probabilities: tuple
    indices: torch.Tensor
    internal: k.Snapshot
    exact: k.Snapshot
    output: torch.Tensor
    pred: dict


def read(stack, model, evidence):
    probabilities, ids = support(evidence)
    w = torch.tensor([(float(p), float(1 - p)) for p in probabilities], dtype=k.DT)
    internal = k.selected(stack, model, w)
    exact = k.selected(stack, model, w, direct=True)
    clean = model.clean.expand(-1, len(w), -1, -1)
    base = u.apply(model.heads["base"], clean)
    out = base.clone()
    out[:, :, k.CONFLICT] = u.apply(
        model.heads["output"], u.interactions(clean[:, :, k.CONFLICT], w)
    )
    full = n.channel_rule(probabilities)
    raw = {
        "selected": internal.predictions,
        "exact": exact.predictions,
        "output": u.labels(out),
        "posterior": full,
    }
    if not torch.equal(internal.scores[:, :, [0, 3]], base[:, :, [0, 3]]):
        raise ArithmeticError("changed unedited agreement score")
    pred = {m: h[:, ids] for m, h in raw.items()}
    return Replay(probabilities, ids, internal, exact, out, pred)


def verify(reference, replayed):
    if reference.probabilities != replayed.probabilities or not torch.equal(
        reference.indices, replayed.indices
    ):
        raise ArithmeticError("posterior or tool mapping not restored")
    peak = {}
    for a, b in (
        (reference.internal, replayed.internal),
        (reference.exact, replayed.exact),
    ):
        for key, v in k.verify(a, b).items():
            peak[key] = max(peak.get(key, 0), v)
    peak["output"] = k.errors([reference.output], [replayed.output])
    if peak["output"] > TOL or any(
        not torch.equal(v, replayed.pred[m]) for m, v in reference.pred.items()
    ):
        raise ArithmeticError("output or prediction not restored")
    return peak


def changed(old, new, answer):
    before, after = old == answer, new == answer
    return {
        "flipped_tools": int((old != new).any(0).any(-1).sum()),
        "flipped": int((old != new).sum()),
        "agree_flipped": int((old[:, :, [0, 3]] != new[:, :, [0, 3]]).sum()),
        "before": int(before.sum()),
        "after": int(after.sum()),
        "fixed": int((~before & after).sum()),
        "lost": int((before & ~after).sum()),
        "now": int(after[0].sum()),
        "later": int(after[1].sum()),
        "both_before": int(before.all(0).sum()),
        "both_after": int(after.all(0).sum()),
    }


def interaction(both, calibration, new, clean):
    # Start with both errors. Removing the new error leaves calibration only.
    actual = clean - both
    separate = (calibration - both) + (new - both)
    error = (actual - separate).abs()
    return {
        "max_abs": float(error.max()),
        "nonadditive": int((error > TOL).sum()),
        "tools": int((error > TOL).any(0).any(-1).sum()),
    }


def diagnose(replays):
    ordered = [replays[name] for name in ("both", "calibration", "new", "clean")]
    rows = {"selected": [], "exact": [], "output": []}
    prob = []
    for r in ordered:
        for name, s in (
            ("selected", r.internal.scores),
            ("exact", r.exact.scores),
            ("output", r.output),
        ):
            rows[name].append(s[:, r.indices])
        prob.append([r.probabilities[i] for i in r.indices.tolist()])
    terms = [abs(z - x - y + w) for w, x, y, z in zip(*prob, strict=True)]
    return {
        **{name: interaction(*values) for name, values in rows.items()},
        "posterior_nonadditive_tools": sum(x != 0 for x in terms),
        "posterior_max_abs": float(max(terms, default=Fraction(0))),
    }


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    model = n.fit(stack, seed)
    source, y = records(seed)
    clean = revise(source)
    replays = {"clean": read(stack, model, clean)}
    errors = {}
    for name, where in SCENARIOS.items():
        damaged = revise(toggle(source, where))
        before = read(stack, model, damaged)
        replays[name] = before
        restored = damaged.rows.clone()
        mismatch = restored != source
        restored[mismatch] = source[mismatch]
        fixed = revise(restored, damaged)
        withdrawn = revise(damaged.rows, fixed)
        reapplied = revise(restored, withdrawn)
        unrelated = revise(toggle(reapplied.rows, (0, TRAIN), column=5), reapplied)
        errors[name] = {
            "correct": verify(replays["clean"], read(stack, model, fixed)),
            "withdraw": verify(before, read(stack, model, withdrawn)),
            "reapply": verify(replays["clean"], read(stack, model, reapplied)),
            "agreement": verify(replays["clean"], read(stack, model, unrelated)),
        }
    comparisons = {}
    for name in SCENARIOS:
        comparisons[name] = {
            m: changed(h, replays["clean"].pred[m], y)
            for m, h in replays[name].pred.items()
        }
    direct = {name: k.distance(r.internal, r.exact) for name, r in replays.items()}
    if any(
        v > TOL
        for row in direct.values()
        for key, v in row.items()
        if key != "predictions"
    ):
        raise ArithmeticError("exact expansion changed a score or state")
    return {
        "seed": seed,
        "route": model.route,
        "restoration": errors,
        "changes": comparisons,
        "direct": direct,
        "interaction": diagnose(replays),
    }


def evaluate():
    return {
        "tools_per_seed": len(n.GRID) * TEST,
        "queries": u.QUERIES,
        "current_signs": u.SIGNS.long().tolist(),
        "tolerance": TOL,
        "cases": [audit(seed) for seed in SEEDS],
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
