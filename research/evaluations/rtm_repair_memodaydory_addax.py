"""ADDAX. Replay edits, withdrawals and repeated edits against full execution."""

import json
from collections import Counter

import torch

TOL = 1e-10
TOOLS = 4
BATCH = 32


def maxima(x, y):
    """Return the largest absolute error per input, in tool-major order."""
    if x.shape != y.shape or x.shape[0] % TOOLS:
        raise ValueError("mismatched rows")
    err = (x - y).abs().reshape(TOOLS, x.shape[0] // TOOLS, -1).amax(-1)
    if not bool(torch.isfinite(err).all()):
        raise ArithmeticError("nonfinite trajectory")
    return err


def add(table, method, step, field, x, y):
    err = maxima(x, y)
    row = (
        table.setdefault(method, {})
        .setdefault(str(step), {})
        .setdefault(field, {"count": [0] * TOOLS, "max": [0.0] * TOOLS})
    )
    for i, block in enumerate(err):
        row["count"][i] += int((block > TOL).sum())
        row["max"][i] = max(row["max"][i], float(block.max()))


def compare(table, method, step, left, right):
    for name in ("x", "u", "q", "hidden"):
        add(table, method, step, name, getattr(left, name), getattr(right, name))
    for name in ("state", "tail"):
        add(
            table,
            method,
            step,
            name,
            getattr(left.cache, name),
            getattr(right.cache, name),
        )


def interventions(table, method, steps, before, after):
    if len(before) != len(after):
        raise ValueError("mismatched trajectory lengths")
    for step in steps:
        compare(table, method, step, before[step], after[step])


def patch_chain(stack, z, base, edited, steps, errors):
    # Always use the last repaired frame sequence. Reference frames are
    # compared after a transition and do not replace its computed state.
    current = base
    for phase, target in (("edit", edited), ("withdraw", base), ("reapply", edited)):
        current = z.repair(stack, current, target[0].x)
        interventions(errors, phase, steps, current, target)
        for step in steps:
            for name in ("hidden", "state"):
                before, after, actual, expected = [
                    f[step].hidden if name == "hidden" else f[step].cache.state
                    for f in (base, edited, current, target)
                ]
                changed = maxima(before, after) > TOL
                recovered = maxima(actual, expected) <= TOL
                row = errors[phase][str(step)][name]
                counts = row.setdefault("restored", [0] * TOOLS)
                for i, hits in enumerate((changed & recovered).sum(dim=1)):
                    counts[i] += int(hits)


def stale_control(a, net, errors, step, name, old_state, frame):
    # Give this control the correct residual, projected query and gate.
    expected = frame.cache.state
    got = a.g.emit(net, 4, frame.x, frame.u, frame.q, old_state, Counter())
    add(errors, name, step, "state", old_state, expected)
    add(errors, name, step, "hidden", got, frame.hidden)


def audit(a, z, stack, ids, changes, errors):
    if ids.shape != (TOOLS * BATCH, 13):
        raise ValueError("expected four tool-major continuation blocks")
    base = a.drive(stack, ids, site=2, edit=False)
    edit = a.drive(stack, ids, site=2, edit=True)
    interventions(changes, "middle", a.STEPS, base, edit)
    delta = edit[3].cache.state - base[3].cache.state
    for step in a.STEPS:
        old = base[step].cache.state
        stale_control(a, stack.nets[-1], errors, step, "old_state", old, edit[step])
        if step > 3:
            stale_control(
                a, stack.nets[-1], errors, step, "frozen_delta", old + delta, edit[step]
            )

    patch_chain(stack, z, base, edit, a.STEPS, errors)
    # A repeated read changes the later inputs too. The once-only correction
    # below keeps the original repeated interventions on subsequent tokens.
    repeated = a.drive(stack, ids, site=2, edit=False, repeat=True)
    target = a.drive(stack, ids, site=2, edit=True, repeat=True)
    interventions(changes, "repeat", a.STEPS, repeated, target)
    once = z.repair(stack, repeated, target[0].x)
    interventions(errors, "repeat_as_once", a.STEPS, once, target)

    final = a.drive(stack, ids, site=4, edit=False)
    revised = a.drive(stack, ids, site=4, edit=True)
    interventions(changes, "last", a.STEPS, final, revised)


def highest(rows, tool=None):
    return max((max(row["max"]) if tool is None else row["max"][tool]) for row in rows)


def summary(changes, errors):
    recovery = highest(
        row
        for phase in ("edit", "withdraw", "reapply")
        for fields in errors[phase].values()
        for row in fields.values()
    )
    unaffected = highest(
        (
            row
            for table in (changes, errors)
            for method in table.values()
            for fields in method.values()
            for row in fields.values()
        ),
        3,
    )
    last = highest(
        row
        for step, fields in changes["last"].items()
        for key, row in fields.items()
        if step != "0" or key != "hidden"
    )
    return {
        "repair_max": recovery,
        "unrelated_max": unaffected,
        "last_cache_and_future_max": last,
        "repair_ok": recovery <= TOL,
        "unrelated_ok": unaffected <= TOL,
        "last_ok": last <= TOL,
    }


@torch.no_grad()
def evaluate():
    import rtm_repair_memodaydory_gaur as a
    import rtm_repair_memodaydory_zebu as z

    a.t.setup()
    changes = {}
    errors = {}
    for seed in a.SEEDS:
        audit(a, z, a.t.make(seed), a.tokens(seed), changes, errors)
    return {
        "tol": TOL,
        "rows_per_tool": BATCH * len(a.SEEDS),
        "steps": a.STEPS,
        "changes": changes,
        "errors": errors,
        "summary": summary(changes, errors),
    }


if __name__ == "__main__":
    print(
        json.dumps(evaluate(), sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
