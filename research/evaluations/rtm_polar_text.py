"""R5999. Mask the order of matched predicates from two-version systems."""

import numpy as np
import rtm_polar_industry as industry
import rtm_polar_service as service
import rtm_target_text as prev

REG = "103a148b372911cd34886f913f39136e6c90431f"
io = prev.io
DEST = prev.old.data.file(5999, "polar-text")


def order():
    return np.random.default_rng(599901).permutation(192)


def pairs():
    direct = np.array([industry.BASE, service.BASE])
    if direct.shape != (2, 24, 2):
        raise ValueError("Two situations sets expected")
    for a, b in direct.reshape(-1, 2):
        if (
            not a.startswith("uses the new ")
            or a.replace(" the new ", " the old ", 1) != b
        ):
            raise ValueError("The two versions must share a topic")
    negative = np.char.replace(direct[..., ::-1], "uses the ", "does not use the ")
    z = np.stack([direct, negative])
    if (
        len(np.unique(z)) != 192
        or np.intersect1d(z, prev.old.clauses()).size
        or np.intersect1d(z, np.array([prev.plain.PAIRS, prev.neg.PAIRS])).size
    ):
        raise ValueError("Duplicate predicate")
    return z


def report():
    records = np.array([f"Update: {x}\nStatus:" for x in pairs().flat])
    return {
        "run": 5999,
        "registration": REG,
        "axes": "Affirmative and negative records shuffled together. No key or actors.",
    }, {"records": records[order()]}


if __name__ == "__main__":
    io.save(DEST, *report())
