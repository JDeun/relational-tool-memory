"""BULWARK. Minimum fixed-width exact plan codes for five possible priors."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_astrolabe as ast
from rtm_repair_memodaydory_windward import BASE, channels

PRIORS = tuple(range(2, 7))  # eighths
NOW = 2
PLAN_BITS = (len(ast.PLANS) - 1).bit_length()


def winners(left, right):
    """For every p, keep all optimal first actions and the priority plan."""
    chosen, actions = [], []
    for n in PRIORS:
        values = [(8 - n) * x + n * y for x, y in zip(left, right, strict=True)]
        top = max(values)
        ids = [i for i, v in enumerate(values) if v == top]
        chosen.append(ids[0])
        actions.append(tuple(sorted({ast.PLANS[i][0] for i in ids})))
    return tuple(chosen), tuple(actions)


def bits(n):
    if n < 1:
        raise ValueError("Empty dictionary")
    return (n - 1).bit_length()


def dictionary(words):
    """Canonical dense word indices with 4-bit plan slots. No padding."""
    entries = sorted(set(words))
    width = len(entries[0])
    book = 0
    for code, word in enumerate(entries):
        if len(word) != width:
            raise ValueError("Variable length")
        for j, plan in enumerate(word):
            if not 0 <= plan < len(ast.PLANS):
                raise ValueError("Unknown plan")
            book |= plan << (PLAN_BITS * (code * width + j))
    return {word: i for i, word in enumerate(entries)}, book


def recover(book, width, code, j):
    return (book >> (PLAN_BITS * (width * code + j))) & ((1 << PLAN_BITS) - 1)


def update(book, previous, j):
    code = previous[0]
    return code, j, recover(book, len(PRIORS), code, j)


def verify(words):
    """Check fixed-code restoration for every ordered source and target prior.

    The decoder only sees the code, prior index and record-specific dictionary.
    Words are consulted solely to check decoded states against the oracle.
    """
    current, one = dictionary([(w[NOW],) for w in words])
    sequences, many = dictionary(words)
    count = 0
    for word in words:
        current_code = current[(word[NOW],)]
        code = sequences[word]
        if recover(one, 1, current_code, 0) != word[NOW]:
            raise ArithmeticError("Current code")
        if code >= 1 << bits(len(sequences)):
            raise ArithmeticError("Word overflow")

        for i, j in product(range(len(PRIORS)), repeat=2):
            before = (code, i, recover(many, len(PRIORS), code, i))
            after = update(many, before, j)
            undo = update(many, after, i)
            replay = update(many, undo, j)
            if (
                before != (code, i, word[i])
                or after != (code, j, word[j])
                or undo != before
                or replay != after
            ):
                raise ArithmeticError("Prior edit did not round-trip")
            count += 1
    return len(current), len(sequences), count


def conflict(cases):
    """Same canonical current plan, disjoint SETS of optimal future actions."""
    found = {}
    for j, n in enumerate(PRIORS):
        if j == NOW:
            continue
        groups = defaultdict(dict)
        for ab, (word, actions) in cases.items():
            group = groups[word[NOW]]
            for opts, prior_ab in group.items():
                if set(opts).isdisjoint(actions[j]):
                    found[n] = [
                        {
                            "ab": pair,
                            "plans": cases[pair][0],
                            "actions": cases[pair][1][j],
                        }
                        for pair in (prior_ab, ab)
                    ]
                    break
            if n in found:
                break
            group.setdefault(actions[j], ab)
    return found


def record_cases(left, right):
    cases = {}
    for a, b in ast.GRID:
        x, y = (ast.branch_hits(rows, a, b) for rows in (left, right))
        word, actions = winners(ast.scores(x), ast.scores(y))
        for n, winner in zip(PRIORS, word, strict=True):
            ast.check_direct(x, y, Fraction(n, 8), winner)
        cases[a, b] = word, actions
    return cases


def run():
    events = Counter()
    weight = Counter()
    hist = defaultdict(Counter)
    examples = {}
    maxima = {}
    rows = []
    total = checks = 0
    grid_size = len(ast.GRID)
    for index, record in enumerate(product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=4)):
        left, right = (channels(record, p)[0] for p in (0, 4))
        mass = sum(left[0])
        if mass != sum(right[0]):
            raise ArithmeticError("Prior-dependent record")
        total += mass
        cases = record_cases(left, right)
        cur, seq, trials = verify([word for word, _ in cases.values()])
        checks += trials
        if not 1 <= cur <= seq <= grid_size:
            raise ArithmeticError("Invalid partition")
        cb, sb = bits(cur), bits(seq)
        found = conflict(cases)
        stats = {
            "currentCodes": cur,
            "sequenceCodes": seq,
            "currentBits": cb,
            "sequenceBits": sb,
            "extraBits": sb - cb,
        }
        for key, v in stats.items():
            hist[key][v] += 1
            if v > maxima.get(key, -1):
                maxima[key] = v
                examples[key] = {"record": index, "value": v}
        flags = {
            "currentInsufficient": seq > cur,
            "wider": sb > cb,
            "currentOverTwo": cb > 2,
            "sequenceOverTwo": sb > 2,
            "conflict": bool(found),
            **{"conflict" + str(n): n in found for n in PRIORS if n != 4},
        }
        for key, on in flags.items():
            events[key] += int(on)
            weight[key] += mass * int(on)
        for n, example in found.items():
            examples.setdefault(
                "conflict" + str(n),
                {"record": index, "p": str(Fraction(n, 8)), "inputs": example},
            )
        # Encoder tables are optional, since input codes may be computed afresh.
        rows.append(
            [
                cur,
                seq,
                cb,
                sb,
                PLAN_BITS * cur,
                PLAN_BITS * len(PRIORS) * seq,
                grid_size * cb,
                grid_size * sb,
                sum(1 << PRIORS.index(n) for n in found),
            ]
        )
    if total != BASE or checks != len(rows) * grid_size * len(PRIORS) ** 2:
        raise ArithmeticError("Incomplete record or edit grid")
    return {
        "experiment": "BULWARK",
        "plans": ast.PLANS,
        "priors": [str(Fraction(n, 8)) for n in PRIORS],
        "recordIndex": "C0 S0 C1 S1 C2 S2 C3 S3 in binary, most significant first",
        "recordBits": 8,
        "priorBits": bits(len(PRIORS)),
        "gridInputBits": bits(grid_size),
        "rowOrder": [
            "currentCodes",
            "sequenceCodes",
            "currentBits",
            "sequenceBits",
            "currentDecoderBits",
            "sequenceDecoderBits",
            "currentEncoderBits",
            "sequenceEncoderBits",
            "conflictMaskByPriorLSBFirst",
        ],
        "rows": rows,
        "histograms": hist,
        "events": events,
        "mass": {k: str(Fraction(v, total)) for k, v in weight.items()},
        "examples": examples,
        "undoReplayChecks": checks,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
