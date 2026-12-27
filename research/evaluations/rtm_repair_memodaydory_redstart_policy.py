"""REDSTART. Select one source branch before purchasing any observation.

A source response updates the decoded answer, never the selected write.
Mask bits describe requested readers, including a small read discarded
by fallback. The embedding-only arm has no layer or lexical read.
"""

from typing import NamedTuple

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p

LOCK = {
    "offNext": "internal",
    "removed": "full",
    "hidden": "internal",
    "nativeSwap": "full",
}
SMALL, GROUP, ORIG0, ORIG4, WORD, DIAG, ORIG2 = (1, 2, 4, 8, 16, 32, 64)
RAW = {"tri": WORD, "emb": 0, "l0": ORIG0, "l2": ORIG2, "l4": ORIG4, "lin4": ORIG4}
DIAGNOSTICS = ("isolated", "position", "masked")
CONTEXT = (
    "context",
    "hidden",
    "nativeSwap",
    "wordPrior",
    "wordPaired",
    "wordStop",
    "wordSource",
)
ALL = {"allGroup": "group", "allSmall": "small", "uncut": "removed"}
PATHS = {
    **dict.fromkeys(
        (
            "internal",
            "full",
            "opposite",
            "fullOpposite",
            "independent",
            "dependent",
            "stop",
            "alwaysS",
        ),
        "small",
    ),
    **dict.fromkeys(("fold", "fullFold"), "fold"),
    **dict.fromkeys(("plain", "fullPlain", "offNext", "removed"), "removed"),
    **{name: name for name in ("fixed", "value", "output", "retrain", "group")},
    **ALL,
}
FALLBACK = ("full", "fullFold", "fullPlain", "removed", "fullOpposite")


class Belief(NamedTuple):
    drift: float
    marginal: tuple
    conditional: tuple
    mixed: tuple


def belief(audit, pairs, triples):
    marginal = p.channel(pairs)
    if len(triples) != len(pairs):
        raise ValueError("missing observations")
    counts = [[0, 0], [0, 0]]
    positives = [[0, 0], [0, 0]]
    for (r, z, s), (rr, ss) in zip(triples, pairs, strict=True):
        if (r, s) != (rr, ss) or z not in (0, 1):
            raise ValueError("unmatched passive and source observations")
        counts[z][r] += 1
        positives[z][r] += s
    if counts != [[10, 6], [6, 10]]:
        raise ValueError("expected six passive errors per source")
    conditional = tuple(
        tuple((positives[z][r] + 0.5) / (counts[z][r] + 1) for r in (0, 1))
        for z in (0, 1)
    )
    mixed = tuple(
        tuple((conditional[z][r] + marginal[r]) / 2 for r in (0, 1)) for z in (0, 1)
    )
    return Belief(p.drift(audit), marginal, conditional, mixed)


def read(name, values, role):
    """Assemble A, B and the two endpoint probabilities before inspection."""
    if name in RAW:
        return tuple(values[name]), 0 if name == "tri" else 3, RAW[name]
    ua, ub, ue = values["unknown"]
    if (
        name in CONTEXT
        or name in DIAGNOSTICS
        or name in ("finish", "adaptive0", "hybrid")
    ):
        cmd = name in ("adaptive0", "hybrid")
        replace = ue and name not in ("finish", "adaptive0")
        mask = 0
        fields = []
        for j, unknown in enumerate((ua, ub)):
            use_raw = cmd and unknown
            fields.append(values["l0" if use_raw else "word"][j])
            mask |= ORIG0 if use_raw else WORD
        if replace and name in DIAGNOSTICS:
            fields.extend(values[name])
            mask |= DIAG
        else:
            fields.extend(values["lin4" if replace else "word"][2:])
            mask |= ORIG4 if replace else WORD
        return tuple(fields), 0 if mask == WORD else 3, mask

    path = PATHS[name]
    if name in ALL:
        ua = ub = ue = True
    if not (ua or ub or ue):
        return tuple(values["word"]), 0, WORD
    source = role ^ int(name in ("opposite", "fullOpposite"))
    original = values[path][source]
    fields = list(original)
    mask = GROUP if path == "group" else SMALL
    for start, stop, unknown in ((0, 1, ua), (1, 2, ub), (2, 4, ue)):
        if not unknown:
            fields[start:stop] = values["word"][start:stop]
            mask |= WORD
        elif name in FALLBACK and any(
            abs(x - 0.5) < 0.25 for x in original[start:stop]
        ):
            fields[start:stop] = values["lin4" if start == 2 else "l0"][start:stop]
            mask |= ORIG4 if start == 2 else ORIG0
    route = 3 if path in ("removed", "retrain", "output") else source + 1
    return tuple(fields), route, mask


def compile_one(name, values, ctx, prior, sign, lock=None):
    if prior not in (0, 1) or sign not in (0, 1):
        raise ValueError("expected source role and XOR bit")
    if (name in LOCK) != (lock is not None) or (
        lock is not None and (len(lock) != 2 or any(a not in range(4) for a in lock))
    ):
        raise ValueError("incorrect inspection lock")

    def answer(x):
        return g.answer(x) ^ int(sign)

    before = 1 - ctx.drift if prior else ctx.drift
    base = g.margin(read(name, values, g.answer(before))[0], before)
    scores, costs = [base], []
    record = {
        "base": answer(base),
        "early": [],
        "action": [],
        "post": [],
        "bits": [],
        "route": [],
    }
    for z in (0, 1):
        q = p.posterior(before, z, p.PASSIVE)
        fields, route, mask = read(name, values, g.answer(q))
        costs.append(mask)
        early = g.margin(fields, q)
        record["early"].append(answer(early))
        scores.append(early)
        if name in ("independent", "wordPrior"):
            law = ctx.marginal
        elif name in ("dependent", "wordPaired"):
            law = ctx.conditional[z]
        else:
            law = ctx.mixed[z]
        if lock is not None:
            act = int(lock[z])
        elif name in ("stop", "wordStop"):
            act = 0
        elif name in ("alwaysS", "wordSource"):
            act = 1
        else:
            act = p.choose(fields, q, law)
        record["action"].append(act)
        answers = []
        for bit in (0, 1):
            changed, source = p.observe(fields, q, law, act, bit)
            prob = g.margin(changed, source)
            scores.append(prob)
            answers.append(answer(prob))
        record["bits"].append(answers)
        record["post"].append(answers.copy())
        record["route"].append([route, route])
    return record, scores, costs
