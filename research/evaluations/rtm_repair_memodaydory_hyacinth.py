"""HYACINTH. Rebuild one source profile from a single edited sufficient count."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_crocus as c


def revise(hist, old, new):
    row = list(hist[0])
    if old == new or row[old] < 1:
        raise ValueError("invalid edit")
    row[old] -= 1
    row[new] += 1
    return (tuple(row), *hist[1:])


def fit(hist):
    out = c.m.mixture(hist)
    if all(map(sum, hist)):
        out["direct"] = c.direct(hist)
    return out


def rebuild(reports, sizes):
    return c.combine(((0,) * 4,) * 4, reports, sizes)


def fit_all(observed, schedules):
    out = {"edited": []}
    for name, records in observed.items():
        sizes = schedules[name]
        rows = []
        for obs in records:
            hist = rebuild(obs, sizes)
            original = fit(hist)
            rows.append(original)
            if name == "weighted":
                i = int(obs[0])
                j = i ^ 1
                changed = str(j) + obs[1:]
                saved = (hist, original)
                for old, new, raw in ((i, j, changed), (j, i, obs), (i, j, changed)):
                    hist = revise(hist, old, new)
                    from_scratch = rebuild(raw, sizes)
                    updated = fit(hist)
                    if hist != from_scratch or updated != fit(from_scratch):
                        raise ArithmeticError("edited sufficient count mismatch")
                    if new == i and (hist, updated) != saved:
                        raise ArithmeticError("revocation changed a profile")
                out["edited"].append(updated)
        out[name] = rows
    return out


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            fit_all(data["observed"], data["arms"]),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
