"""R5053. Separate gains by arrival and read phase under frozen fold weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_fit as fit
import torch
from rtm_revision_gate import RevisionGate

REG = "2fb4159457287466eb854d4575851627e823cb67"
LOCKS = (
    "344865cc8c11ecb719ccd3796cd157322c137e82b9619842e2757eeab553213d",
    "ea1ed148c4cc9c922a330609c0979e961c085d2a7af2c228438ddd5066eae504",
)
t = fit.t
NAMES = ("retain", "outcome", "fixed", "odds")
METHODS = fit.FIT + fit.SWAPS


def load(worst):
    docs = []
    for path, lock in zip([t.path("5049-gate-fit.json"), worst], LOCKS, strict=True):
        assert t.sha(path) == lock
        docs.append(json.loads(path.read_text()))
    assert docs[0]["checks"] == docs[1]["checks"] and docs[0]["keys"] == docs[1]["keys"]
    return docs


def folds(docs):
    for d in docs:
        for a, arm in enumerate(t.ARMS):
            for mode in METHODS:
                source = "internal" if mode in fit.SWAPS else mode
                coef = []
                for h, fold in enumerate(d["weights"][arm][source]):
                    assert fold["held"] == [h, 4 + h] and fold["trained"] == [
                        i for i in range(8) if i % 4 != h
                    ]
                    coef.append(fold["weights"])
                yield (
                    f"{d['run']}/{arm}/{mode}",
                    a,
                    mode,
                    torch.tensor(coef, dtype=torch.float64),
                )


def score(z, plan):
    common = z["common"]
    stage = np.where(common[:, 3] > 0, 2, common[:, 2]).astype(int)
    assert set(stage) <= {0, 1, 2}
    rows, key = z["group"].T
    ix = torch.from_numpy(24 * stage[rows] + key)
    p = {
        k: torch.from_numpy(z[v])
        for k, v in (
            ("read", "read"),
            ("ix", "indices"),
            ("x", "common"),
            ("b", "b"),
            ("c", "c"),
        )
    }

    def aggregate(g):
        return (
            torch.zeros(72, dtype=torch.float64)
            .index_add_(0, ix, g)
            .reshape(3, 24)
            .numpy()
        )

    raw = p["b"] - p["c"].diagonal(dim1=1, dim2=2)
    fixed = np.stack([np.zeros((3, 24))] + [aggregate(raw[:, i]) for i in (3, 4, 5)])
    values = {}
    for label, a, mode, theta in plan:
        x = fit.features(p, a, mode)
        gains = []
        for w in theta:
            d = RevisionGate.probabilities(x, w)[:, :, 1:]
            gains.append(aggregate(-fit.losses(d[rows], p["b"], p["c"])))
        values[label] = np.stack(gains)
    return fixed, values


@torch.no_grad()
def report(worst):
    docs = load(worst)
    plan = list(folds(docs))
    items = []
    for n in range(8):
        src = fit.data.path(n)
        assert t.sha(src) == docs[0]["checks"]["items"][n]["hash"]
        with np.load(src) as z:
            items.append(score(z, plan))
        print(n, file=sys.stderr, flush=True)
    keys = docs[0]["keys"]
    fixed = np.stack([item[0] for item in items])
    f = np.concatenate([fixed[:4, 2].mean(0).sum(0), fixed[4:, 3].mean(0).sum(0)])
    maxerr = float(abs(f - fit.data.references()["fixed"]).max())
    results = {}
    totals = {}
    for label, _, mode, _ in plan:
        run, arm, _ = label.split("/")
        expected = docs[int(run == "5052")]["scores"][arm][mode]
        v = np.stack([item[1][label] for item in items], axis=1)
        held = v[np.arange(8) % 4, np.arange(8)]
        avg = held.reshape(2, 4, 3, 24).mean(1).transpose(1, 0, 2).reshape(3, 48)
        maxerr = max(
            maxerr,
            float(abs(held.sum(1) - expected["panels"]).max()),
            float(abs(avg.sum(0) - expected["means"]).max()),
        )
        totals[label] = v.tolist()
        if mode == "internal":
            guard = np.array([not k.endswith("/all") for k in keys])
            worst = int(np.where(guard, avg.sum(0), np.inf).argmin())
            results[label] = {
                "worst": keys[worst],
                "parts": avg[:, worst].tolist(),
                "earlyHalf": bool(avg[:2, worst].sum() <= avg[:, worst].sum() / 2),
                "average": avg[:, ~guard].mean(1).tolist(),
            }
    assert maxerr < 1e-12
    return {
        "run": 5053,
        "registration": REG,
        "sources": LOCKS,
        "keys": keys,
        "fixed": fixed.tolist(),
        "names": NAMES,
        "phases": ["waiting", "observed", "reread"],
        "scores": totals,
        "results": results,
        "error": maxerr,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--worst", type=Path, default=t.path("5052-gate-worst.json"))
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(4)
    print(
        json.dumps(
            report(p.parse_args().worst), sort_keys=True, indent=2, allow_nan=False
        )
    )
