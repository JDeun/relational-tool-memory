"""BISON. Fit relative positions on new balanced and independently confirmed incidents."""

import json
import random

SEED = 1813101
LAWS = ((13, 1, 1, 1), (7, 5, 3, 1), (4, 4, 4, 4))


def offset(law, word):
    if not 0 <= word < sum(law):
        raise ValueError("word outside the law")
    for i, n in enumerate(law):
        if word < n:
            return i
        word -= n
    raise AssertionError


def learn(records):
    counts = [[0] * 4 for _ in range(12)]
    for tool, report, position in records:
        if not (0 <= tool < 3 and 0 <= report < 4 and 0 <= position < 4):
            raise ValueError("bad confirmation")
        counts[4 * tool + report][position] += 1
    return counts


def simulate():
    rng = random.Random(SEED)
    records = []
    for tool, law in enumerate(LAWS):
        for position in range(4):
            for _ in range(64):
                j = (position + offset(law, rng.randrange(16))) % 4
                records.append([tool, j, position])
    return {"seed": SEED, "laws": LAWS, "records": records, "counts": learn(records)}


if __name__ == "__main__":
    print(json.dumps(simulate(), sort_keys=True, separators=(",", ":")))
