"""FUTTOCK. Exact request and amendment costs for two noiseless bits."""

import json
from fractions import Fraction as F
from itertools import product

# Setting order is 00, 01, 10, 11. A selects the high bit.
BITS = (2, 1)
INPUTS = tuple(range(4))
EDITS = {"keep": INPUTS, "invert": (3, 2, 1, 0), "zero": (0,) * 4, "one": (3,) * 4}
TABLES = {
    "XOR": (0, 1, 1, 0),
    "OR": (0, 1, 1, 1),
    "A": (0, 0, 1, 1),
    "Aonly": (0, 0, 1, 0),
    "B": (0, 1, 0, 1),
    "Bonly": (0, 1, 0, 0),
}
REQUESTS = {"first": (0,), "second": (1,), "joint": (0, 1)}
CHANGES = ("confirm", "withdraw", "flipBoth", "flipFirst", "flipSecond")


def candidates(role):
    """Retain all pairs consistent with the observed first three settings."""
    first = [k for k in ("XOR", "OR") if TABLES[k][:3] == (0, 1, 1)]
    second = [
        k for k in ("A", "Aonly", "B", "Bonly") if TABLES[k][:3] == TABLES[role][:3]
    ]
    return tuple(product(first, second))


def observe11(pair):
    return tuple(TABLES[k][3] for k in pair)


def identify(pairs, reply):
    result = tuple(p for p in pairs if observe11(p) == reply)
    if len(result) != 1:
        raise ArithmeticError("The intervention did not identify exactly one pair")
    return result


def labels(pairs, edit, request):
    """A tuple of independently determined decisions, including abstentions."""

    def consensus(setting, mode):
        answers = {TABLES[p[mode]][setting] for p in pairs}
        return answers.pop() if len(answers) == 1 else None

    return tuple(tuple(consensus(i, m) for m in REQUESTS[request]) for i in EDITS[edit])


def fixed(values):
    def valid(mask):
        return all(
            values[i] == values[j]
            for i, j in product(INPUTS, repeat=2)
            if not ((i ^ j) & mask)
        )

    best = min((m for m in INPUTS if valid(m)), key=int.bit_count)
    edges = sum(b for b in BITS if any(values[i] != values[i ^ b] for i in INPUTS))
    if best != edges:
        raise ArithmeticError("Support mismatch")
    return best


def plan(values, mask=0, observed=0):
    """Return a leaf or (bit, zero-subtree, one-subtree), and optimal read costs."""
    compatible = [i for i in INPUTS if i & mask == observed]
    if not compatible:
        raise ValueError("Invalid observation mask")
    labels_seen = {values[i] for i in compatible}
    if len(labels_seen) == 1:
        return (0, labels_seen.pop()), F(0), 0
    options = []
    for b in BITS:
        if not b & mask:
            left, x, u = plan(values, mask | b, observed)
            right, y, v = plan(values, mask | b, observed | b)
            options.append(((b, left, right), 1 + (x + y) / 2, 1 + max(u, v)))
    return min(options, key=lambda z: (z[1], z[2], -z[0][0]))


def run(tree, i):
    reads = 0
    while tree[0]:
        b = tree[0]
        if reads & b:
            raise ArithmeticError("Duplicate read")
        reads |= b
        tree = tree[1 + int(bool(i & b))]
    return tree[1], reads


def initial(values):
    tree, mean, worst = plan(values)
    answers, used = zip(*(run(tree, i) for i in INPUTS), strict=True)
    counts = [m.bit_count() for m in used]
    support = fixed(values)
    if (
        answers != values
        or F(sum(counts), 4) != mean
        or max(counts) != worst
        or worst > support.bit_count()
        or any(m & ~support for m in used)
    ):
        raise ArithmeticError("Decision tree verification failed")
    summary = {
        "support": "".join(k for k, b in zip("AB", BITS, strict=True) if support & b),
        "root": {0: "", 1: "B", 2: "A"}[tree[0]],
        "mean": mean,
        "worst": worst,
        "pendingRequests": sum(None in y for y in values),
        "pendingAnswers": sum(y.count(None) for y in values),
    }
    return summary, used


def amendment(used, updated):
    """Only original input bits in the mask enter replanning, never past answers."""
    extra = []
    for i, mask in enumerate(used):
        tree, _, _ = plan(updated, mask, i & mask)
        answer, read = run(tree, i)
        if answer != updated[i] or read & mask:
            raise ArithmeticError("Invalid amended path")
        extra.append(read.bit_count())
    return F(sum(extra), len(extra)), max(extra)


def changed(old, new, request):
    previous, used = old[request]
    target, _ = new[request]
    cold, maximum = amendment((0,) * 4, target)
    warm, worst = amendment(used, target)
    if (cold, maximum) != plan(target)[1:] or warm > cold or worst > maximum:
        raise ArithmeticError("Invalid amendment costs")
    changed_answers = sum(
        x != y
        for p, q in zip(previous, target, strict=True)
        for x, y in zip(p, q, strict=True)
    )
    return {
        "none": cold,
        "noneWorst": maximum,
        "all": warm,
        "allWorst": worst,
        "changedAnswers": changed_answers,
    }


def state(pairs, edit):
    rows = {}
    stats = {}
    for req in REQUESTS:
        table = labels(pairs, edit, req)
        stats[req], used = initial(table)
        rows[req] = (table, used)
    if rows["joint"][0] != tuple(
        x + y for x, y in zip(rows["first"][0], rows["second"][0], strict=True)
    ):
        raise ArithmeticError("Decisions were not independent")
    stats["savedVsSeparate"] = (
        stats["first"]["mean"] + stats["second"]["mean"] - stats["joint"]["mean"]
    )
    return stats, rows


def case(role, edit):
    pairs = candidates(role)
    if len(pairs) != 4 or len(set(map(observe11, pairs))) != 4:
        raise ArithmeticError("Invalid joint hypotheses")
    pre, pending = state(pairs, edit)
    results = {}
    for pair in pairs:
        reply = observe11(pair)
        post, confirmed = state(identify(pairs, reply), edit)
        changes = {"confirm": (pending, confirmed), "withdraw": (confirmed, pending)}
        for key, mask in zip(CHANGES[2:], ((1, 1), (1, 0), (0, 1)), strict=True):
            other = tuple(x ^ b for x, b in zip(reply, mask, strict=True))
            _, revised = state(identify(pairs, other), edit)
            changes[key] = (confirmed, revised)
        moves = {
            tag: {k: changed(old, new, k) for k in REQUESTS}
            for tag, (old, new) in changes.items()
        }
        for k, modes in REQUESTS.items():
            for tag, (old, new) in changes.items():
                active = {"flipFirst": (0,), "flipSecond": (1,)}.get(tag, (0, 1))
                for i, setting in enumerate(EDITS[edit]):
                    expected = tuple(setting == 3 and mode in active for mode in modes)
                    actual = tuple(
                        a != b for a, b in zip(old[k][0][i], new[k][0][i], strict=True)
                    )
                    if expected != actual:
                        raise ArithmeticError("Unrelated setting or mode changed")
            if (
                post[k]["pendingAnswers"]
                or moves["confirm"][k]["changedAnswers"] != pre[k]["pendingAnswers"]
                or moves["withdraw"][k]["changedAnswers"] != pre[k]["pendingAnswers"]
            ):
                raise ArithmeticError(
                    "Unexpected change outside the uncertain settings"
                )
        results["+".join(pair)] = {"after": post, "moves": moves}
    return {"before": pre, "confirmed": results}


def average(items):
    items = list(items)
    return sum(items, F(0)) / len(items)


def summary(cases):
    before = [a["before"] for a in cases.values()]
    confirmed = [b for a in cases.values() for b in a["confirmed"].values()]
    after = [c["after"] for c in confirmed]

    def costs(group):
        return {k: average(z[k]["mean"] for z in group) for k in REQUESTS} | {
            "savedVsSeparate": average(z["savedVsSeparate"] for z in group)
        }

    moves = {
        tag: {
            k: {
                policy: average(c["moves"][tag][k][policy] for c in confirmed)
                for policy in ("none", "all")
            }
            for k in REQUESTS
        }
        for tag in CHANGES
    }
    return {"before": costs(before), "after": costs(after), "moves": moves}


def report():
    cells = {e: {role: case(role, e) for role in ("A", "B")} for e in EDITS}
    summaries = {e: summary(c) for e, c in cells.items()}
    if summaries["keep"] != summaries["invert"]:
        raise ArithmeticError("Inverting independent uniform bits changed read costs")
    return {"cases": cells, "equalWeight": summaries, "inputsPerCase": 4}


if __name__ == "__main__":
    print(json.dumps(report(), default=str, sort_keys=True))
