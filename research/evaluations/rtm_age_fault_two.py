"""R1099. Decide whether to recheck immediately after the first signed answer."""

from itertools import combinations

import numpy as np
import rtm_age_fault_actions_score as previous
import torch

study = previous.study
b, root, digest, trial = study.b, study.root, study.digest, study.trial
PATH = root / "rtm-autoresearch-1099-forecasts.json.gz"
PAIRS = list(combinations(range(4), 2))


def pick(conflict, disagrees):
    i = next((k for k in range(2) if conflict[k]), 2)
    j = next((k for k in range(i + 1, 3) if conflict[k]), 3)
    quick, wait = PAIRS.index((i, i + 1)), PAIRS.index((i, j))
    return {
        "adaptive": quick if disagrees[i] else wait,
        "reverse": wait if disagrees[i] else quick,
        "next": quick,
        "conflict": wait,
        "last": PAIRS.index((i, 3)),
    }, i


def paths(args, steps, bits, one):
    first, prior, rows, ledger, h = args
    conflict = [ledger[t] != rows[t][3] for t in steps]
    disagrees = [int(bits[k] != rows[t][3]) for k, t in enumerate(steps)]
    choices, idx = pick(conflict, disagrees)
    outputs = []
    for i, j in PAIRS:
        a, c = steps[i], steps[j]
        revised = list(rows)
        revised[a] = trial.study.condition(rows[a], bits[i], 0.001)
        revised[c] = trial.study.condition(rows[c], bits[j], 0.001)

        def replay(revised=revised):
            return trial.study.compact((first, prior, revised, ledger, h))[0].clip(0, 1)

        both = replay()
        np.testing.assert_allclose(both[:c], one[i, :c], rtol=0, atol=1e-10)
        both[:c] = one[i, :c]
        revised[c] = rows[c]
        np.testing.assert_allclose(replay(), one[i], rtol=0, atol=1e-10)
        outputs.append(both)
    j = PAIRS[choices["adaptive"]][1]
    return {
        "choices": choices,
        "first": idx,
        "flags": disagrees,
        "reversal": disagrees[idx] != disagrees[j],
        "outputs": np.stack(outputs).tolist(),
    }


def prepare():
    raw = b.fresh.read(trial.prev.signed.RAW)
    single = b.fresh.read(study.PATH)
    assert digest(single) == previous.LOCK
    _, _, _, plans, _ = trial.prev.load()
    _, steps = plans["immediate"]
    entries = []
    for j, (_, args) in enumerate(trial.study.full.cases(range(20))):
        bits = raw["entries"][j]["replies"]
        entries.append(paths(args, steps[j], bits, np.asarray(single["outputs"][j])))
        if (j + 1) % 32 == 0:
            print(j + 1, flush=True)
    assert len(entries) == 192
    return {"run": 1099, "source": previous.LOCK, "entries": entries}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
