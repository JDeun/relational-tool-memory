"""DOWITCHER. Matched paid observations, same-head restrictions and exact stopping."""

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p


def bucket(x):
    return 2 * g.answer(x) + int(max(x, 1 - x) >= 0.75)


def calibration(rows, truth):
    """Cross-fitted command predictions only. One pseudocount in each class."""
    counts = [[[1, 1] for _ in range(4)] for _ in range(2)]
    for probs, labels in zip(rows, truth, strict=True):
        for j in range(2):
            counts[j][bucket(probs[j])][labels[j]] += 1
    return tuple(tuple(b / (a + b) for a, b in line) for line in counts)


def initial(tri, cal, kind):
    if kind == "nominal":
        return tuple(tri)
    return tuple((tri[j] + cal[j][bucket(tri[j])]) / 2 for j in (0, 1)) + tuple(tri[2:])


def restrict(values, method, role):
    """Change only the requested fields of the same fitted reader."""
    if method in ("output", "written"):
        return tuple(values[method][role]), role + 1 if method == "written" else 3
    if method in (
        "lex",
        "tri",
        "emb",
        "linear",
        "position",
        "triple",
        "lowrank",
        "l0",
        "l2",
        "l4",
        "lin0",
        "lin2",
        "lin4",
    ):
        return tuple(values[method]), 3 if method in (
            "l0",
            "l2",
            "l4",
            "lin0",
            "lin2",
            "lin4",
        ) else 0
    if method == "removed":
        return tuple(values["removed"][role]), 3
    source = role ^ int(method in ("opposite", "fullOpposite"))
    changed = values["native"][source]
    original = values["removed"][role]
    if method in ("full", "fullOpposite"):
        indices = (0, 1, 2, 3)
    elif method == "commands":
        indices = (0, 1)
    elif method == "endingOnly":
        indices = (2, 3)
    elif method in ("internal", "opposite"):
        indices = (role,)
    else:
        raise ValueError("unknown intervention")
    return tuple(
        changed[j] if j in indices else original[j] for j in range(4)
    ), source + 1


def exact(updated, r, role):
    """Use endpoints after conditioning, so the unknown value is still in [0,1]."""
    u, v = updated[2:]
    if g.answer(u) == g.answer(v):
        return (u + v) / 2, 0
    edges = []
    for value in (0.0, 1.0):
        known = list(updated)
        known[1 - role] = value
        edges.append(g.margin(known, r))
    if g.answer(edges[0]) == g.answer(edges[1]):
        return sum(edges) / 2, 1
    return g.margin(updated, r), 2


def compile_one(values, ctx, kind, cal):
    first = initial(values["tri"], cal, kind)
    law = ctx.channel

    def answer(x):
        return g.answer(x) ^ ctx.sign

    start = g.margin(first, ctx.q)
    record = {
        "base": answer(start),
        "early": [],
        "action": [],
        "route": [],
        "post": [],
        "bits": [],
    }
    scores = [start]
    used = []
    for z in (0, 1):
        q = p.posterior(ctx.q, z, p.PASSIVE)
        passive = g.margin(first, q)
        act = p.choose(
            first, q, law, kind if kind in ("stop", "alwaysS") else "internal"
        )
        record["early"].append(answer(passive))
        record["action"].append(act)
        scores.append(passive)
        detail = []
        for k in ("post", "bits", "route"):
            record[k].append([])
        for bit in (0, 1):
            observed, r = p.observe(first, q, law, act, bit)
            shallow = g.margin(observed, r)
            role = g.answer(r)
            if kind == "eager":
                prob, code, reads = shallow, 0, 0
            else:
                method = {
                    "stop": "internal",
                    "nominal": "internal",
                    "alwaysS": "internal",
                    "fold": "internal",
                    "early": "internal",
                    "earlyDirect": "l2",
                }.get(kind, kind)
                fields, code = restrict(values, method, role)
                short = kind in ("early", "earlyDirect")
                if short:
                    fields = (*fields[:2], *first[2:])
                fresh, _ = p.observe(fields, q, law, act, bit)
                prob = g.margin(fresh, r, kind == "fold")
                reads = 2
                if short:
                    approx, reads = exact(fresh, r, role)
                    if answer(approx) != answer(prob):
                        raise ArithmeticError("unsafe stop")
                    prob = approx
                    if reads == 0:
                        code = 0
            for k, v in (
                ("post", answer(shallow)),
                ("bits", answer(prob)),
                ("route", code),
            ):
                record[k][-1].append(v)
            detail.append(reads)
            scores.extend((shallow, prob))
        used.append(detail)
    return record, scores, used
