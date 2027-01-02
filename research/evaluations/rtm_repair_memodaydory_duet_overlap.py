"""Post-score scope audit. No fitting, outcomes, model imports or new probes."""

import json
import sys
from collections import Counter
from pathlib import Path


def keys(item, i):
    p0, p1, base = item["past"]
    first, second = item["probes"][i]
    x, u = item["x"], first[0]
    # Binary encoding is bijective to the signed features on a complete pair.
    constant = (base[2], p0[2] ^ p1[2], first[2] ^ second[2])
    rows = tuple(((x >> j) & 1, (u >> j) & 1) for j in range(4))
    return (constant, rows), (constant, tuple(sorted(rows)))


def report(history):
    splits = ("train", "validation")
    result = {}
    for i, kind in enumerate(("chosen", "orthogonal", "irrelevant")):
        result[kind] = {}
        for j, view in enumerate(("ordered", "permutationInvariant")):
            train, validation = (
                Counter(keys(r, i)[j] for r in history[s]) for s in splits
            )
            result[kind][view] = {
                "trainingTypes": len(train),
                "validationTypes": len(validation),
                "newTypes": len(validation.keys() - train.keys()),
                "rowsWithTrainingKey": sum(
                    n for k, n in validation.items() if k in train
                ),
                "sameCounts": train == validation,
            }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            report(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True, indent=2
        )
    )
