"""VISCACHA. Chain sparse corrections and test when token reuse breaks."""

import json
from collections import Counter

import torch

TOL = 1e-10
PHASES = ("edit", "withdraw", "reapply")
FIELDS = ("x", "u", "q", "state", "tail", "hidden")
TARGETS = ("state", "hidden", "decision")


def errors(left, right):
    if left.shape != right.shape or left.ndim < 2:
        raise ValueError("unequal shapes")
    diff = (left - right).abs().flatten(1).amax(1)
    if not bool(torch.isfinite(diff).all()):
        raise ArithmeticError("nonfinite difference")
    return diff


def field(frame, key):
    return getattr(frame.cache if key in ("state", "tail") else frame, key)


def changes(left, right):
    if left.hidden.ndim != 2 or left.hidden.shape[1] != 8:
        raise ValueError("expected eight final coordinates")
    return {
        "state": errors(left.cache.state, right.cache.state) > TOL,
        "hidden": errors(left.hidden, right.hidden) > TOL,
        # PyTorch returns the index of the first maximum on ties.
        "decision": left.hidden.argmax(1) != right.hidden.argmax(1),
    }


def counts(masks):
    return {k: int(v.sum()) for k, v in masks.items()}


def audit(current, target, changed):
    last = len(target) - 1
    if last not in current or any(k < 0 or k > last for k in current):
        raise ValueError("invalid sparse frame indices")
    maxima = {
        name: max(
            float(errors(field(v, name), field(target[k], name)).max())
            for k, v in current.items()
        )
        for name in FIELDS
    }
    mismatch = changes(current[last], target[last])
    return {
        "max_abs": maxima,
        "final_error": counts(mismatch),
        "restored": counts({k: v & ~mismatch[k] for k, v in changed.items()}),
    }


def chain(m, stack, original, edited, positions):
    """Each transition uses its predecessor's reconstructed endpoints."""
    changed = changes(original[-1], edited[-1])
    current = original
    phases = {}
    keys = None
    for phase, target in zip(PHASES, (edited, original, edited), strict=True):
        replacement = {pos: target[pos].x for pos in positions}
        current = m.repair(stack, current, replacement, method="map")
        if keys is None:
            keys = sorted(current)
        if keys != sorted(current):
            raise ValueError("endpoint set changed after repair")
        phases[phase] = audit(current, target, changed)
    return {"changed": counts(changed), "endpoints": keys, "phases": phases}, current


def inputs2(t, stack, ids):
    """Compute actual layer-two inputs after the preceding recurrent/MLP pair."""
    net = stack.nets[0]
    g = t.t.g
    cache = t.t.expand(stack.prev[0], len(ids))
    count = Counter()
    out = []
    for word in ids.unbind(1):
        x = stack.ctx.net.w["model.embed_tokens.weight"][word]
        cache, u, q = g.project(net, cache, x, count)
        out.append(g.emit(net, 0, x, u, q, cache.state, count))
    return out


def onset(old, new):
    """Histogram of the first differing token per row, including no difference."""
    if not old or len(old) != len(new):
        raise ValueError("invalid trajectory lengths")
    unseen = torch.ones(len(old[0]), dtype=torch.bool)
    hist = {}
    for j, (a, b) in enumerate(zip(old, new, strict=True)):
        different = errors(a, b) > TOL
        n = int((unseen & different).sum())
        if n:
            hist[str(j)] = n
        unseen &= ~different
    hist["none"] = int(unseen.sum())
    return hist


def changed_input(stale, fixed, actual, where, first2):
    # Stale uses the original layer-two input sequence throughout, so all of
    # its edits, including the one after the changed token, stay in place.
    if len(fixed) != len(actual):
        raise ValueError("token count changed")
    result = {"token": where, "input2": first2}
    for key in ("x", "state", "hidden"):
        result[key] = onset(
            [field(f, key) for f in fixed], [field(f, key) for f in actual]
        )
    result["final_error"] = counts(changes(stale[len(actual) - 1], actual[-1]))
    return result


def summarize(rows):
    overall = {}
    for name in TARGETS:
        overall[name] = {
            "changed": sum(row["changed"][name] for row in rows),
            "stale_error": sum(row["new_token"]["final_error"][name] for row in rows),
            "restored": {
                phase: sum(row["phases"][phase]["restored"][name] for row in rows)
                for phase in PHASES
            },
            "error": {
                phase: sum(row["phases"][phase]["final_error"][name] for row in rows)
                for phase in PHASES
            },
        }
    overall["max_abs"] = max(
        max(p["max_abs"].values()) for r in rows for p in r["phases"].values()
    )
    overall["repair_ok"] = overall["max_abs"] <= TOL and not any(
        overall["decision"]["error"].values()
    )
    return overall


@torch.no_grad()
def evaluate():
    import rtm_repair_memodaydory_marmot as m
    import rtm_repair_memodaydory_tapir as t

    t.t.setup()
    rows = []
    for seed in t.SEEDS:
        stack = t.t.make(seed)
        for layout in t.LAYOUTS:
            ids = t.tokens(seed, layout)
            original = t.drive(stack, ids, layout)
            layer2 = inputs2(t, stack, ids)
            for edit in t.EDITS:
                positions = sorted(int(layout[i]) for i in edit)
                where = positions[0] + 1
                edited = t.drive(stack, ids, layout, edit=edit)
                row, stale = chain(m, stack, original, edited, positions)
                modified = ids.clone()
                modified[:, where] = 8
                # Tool effects are indexed by layout, even when token 8 has
                # replaced the token at the second question position.
                actual = t.drive(stack, modified, layout, edit=edit)
                first2 = onset(layer2, inputs2(t, stack, modified))
                rows.append(
                    {
                        "seed": seed,
                        "layout": layout,
                        "edit": edit,
                        **row,
                        "new_token": changed_input(
                            stale, edited, actual, where, first2
                        ),
                    }
                )
    return {"tol": TOL, "rows_per_case": 32, "cases": rows, "summary": summarize(rows)}


if __name__ == "__main__":
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
