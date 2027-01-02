"""Controlled local tool histories for corrections to a cached prompt.

Only the harness sees error and target. The recorded and checked observations
are on different words. A change persists while an erroneous log entry does not.
"""

import random
import re
import sqlite3
from contextlib import closing
from itertools import product

# Interleave before shuffling to separate the repeats without an alphabet split.
_WORDS = """
ace act age aid aim air ale ant ape arc arm art
ash axe bag ban bar bat bay bed bee bet bib bin
bit bob bog bow box boy bud bug bun bus cab can
cap car cat cob cod cog cop cow cub cue cup cut
dad dam day den dew die dig dog dot dye ear eel
egg elf elm end eye fan fax fin fir fit fix fly
flu fog fox fun fur gap gas gem gin god gum gun
gut guy ham hat hay hen hip hit hog hop hug hut
ice ink inn ion jam jar jaw jet job jog joy jug
key kid kin kit lab lad lap law leg lid lip log
lot man map mat men mix mob mop mud mug net nib
nip nod nut oak oar oat oil ore owl pad pan paw
pea pen pet pie pig pin pit pod pop pot pup rag
ram rap rat ray red rib rim rip rod row rub rug
run rye sap saw sea set sin sip sir ski sky son
sun tag tea tie tin toe top toy tub van war zoo
""".split()  # noqa: SIM905


def _invoke(tool, ignore_case, pair):
    pattern, subject = pair
    if tool == "RE":
        flags = re.IGNORECASE if ignore_case else 0
        return int(re.fullmatch(re.escape(pattern), subject, flags) is not None)
    if tool == "SQL":
        statement = (
            "SELECT ? = ? COLLATE NOCASE"
            if ignore_case
            else "SELECT ? = ? COLLATE BINARY"
        )
        with closing(sqlite3.connect(":memory:")) as db:
            return db.execute(statement, (pattern, subject)).fetchone()[0]
    raise ValueError("unknown tool")


def _select_probe(previous, recorded, word):
    # The ASCII candidates can be evaluated under both explanations without
    # calling either tool. The exact match gives no evidence for either one.
    for subject in (word, word.capitalize()):
        matches = (word == subject, word.lower() == subject.lower())
        if matches[previous] != matches[recorded]:
            return [word, subject]
    raise ValueError("indistinguishable hypotheses")


def _current(first, second, error):
    return [first if error else 1 - first, second]


def _execute(tools, current, query, order):
    return [_invoke(tools[i], current[i], query[i]) for i in order]


def _case(repeat, bits, words):
    first, second, error, reverse = bits
    current = _current(first, second, error)
    tools = ["SQL", "RE"]
    if first ^ second ^ error ^ reverse ^ repeat:
        tools.reverse()
    order = [reverse, 1 - reverse]
    pairs = [[word, word.capitalize()] for word in words]
    prior = pairs[:2]
    recent = pairs[2]
    query = pairs[4:]
    history = [
        _invoke(tools[0], first, prior[0]),
        _invoke(tools[1], second, prior[1]),
    ]
    recorded = _invoke(tools[0], current[0], recent) ^ error
    probe = _select_probe(history[0], recorded, words[3])
    checked = _invoke(tools[0], current[0], probe)
    return {
        "tools": tools,
        "history": history,
        "recorded": recorded,
        "checked": checked,
        "order": order,
        "prior": prior,
        "recent": recent,
        "probe": probe,
        "query": query,
        "error": error,
        "target": _execute(tools, current, query, order),
        "calls": {"observed": 3, "check": 1, "target": 2},
    }


def cases(repeat):
    """Generate the 16 settings of a fully crossed four-bit design."""
    if type(repeat) is not int or repeat not in (0, 1):
        raise ValueError("repeat must be 0 or 1")
    rng = random.Random(507101001 + repeat)
    words = _WORDS[repeat::2]
    conditions = list(product((0, 1), repeat=4))
    rng.shuffle(words)
    rng.shuffle(conditions)
    return [
        _case(repeat, bits, words[6 * i : 6 * i + 6])
        for i, bits in enumerate(conditions)
    ]


def verify(case, guesses):
    """Run both tools again in answer order, without reading cached labels."""
    if len(guesses) != 2 or any(g not in (0, 1) for g in guesses):
        raise ValueError("two binary answers required")
    current = _current(*case["history"], case["error"])
    actual = _execute(case["tools"], current, case["query"], case["order"])
    return [bool(y == g) for y, g in zip(actual, guesses, strict=True)]
