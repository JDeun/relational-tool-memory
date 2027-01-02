"""A paired test of two successive annotated transfers, not executable tool accuracy."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_hop_links import allocate, tasks
from rtm_hop_source import read_sources

SCOPES = ("normal", "reordered", "hidden", "masked", "bad")
NAMES = (
    "first",
    "name",
    "lexical",
    "schema",
    "embedding",
    "prior",
    "linear",
    "inside",
    "removed",
    "late",
    "erase",
    "reverse",
)
METRICS = ("first", "second", "both")


def labels(bucket, j):
    questions = tasks(bucket, 508104001 + j)
    y = []
    n = []
    single = []
    seen = set()
    for pair in questions:
        family = pair[0][2]
        assert family == pair[1][2]
        single.append(family not in seen)
        seen.add(family)
        y.append([v[1] for v in pair])
        n.append([len(x[0]["options"]) for x in pair])
    return np.array(y), np.array(n), np.array(single)


def hits(a, y):
    ok = a == y
    return np.column_stack((ok, ok.all(1)))


def totals(h):
    return dict(zip(METRICS, h.sum(0).tolist(), strict=True))


def difference(a, b):
    d = a.astype(int) - b.astype(int)
    return {
        name: {
            "gain": int(sum(v > 0)),
            "loss": int(sum(v < 0)),
            "gap": int(v.sum()),
            "leave_min": int(v.sum() - v.max()),
        }
        for name, v in zip(METRICS, d.T, strict=True)
    }


def checked(outputs, y, n):
    if set(outputs) != set(SCOPES):
        raise ValueError("scope")
    results = {}
    for scope in SCOPES:
        choices = outputs[scope]
        if set(choices) != set(NAMES):
            raise ValueError("missing method")
        results[scope] = {}
        for key in NAMES:
            ids = np.asarray(choices[key])
            if ids.dtype.kind not in "iu" or ids.size != y.size or ids.ndim != 1:
                raise ValueError("bad index type")
            a = ids.reshape(y.shape)
            if not ((0 <= a) & (a < n)).all():
                raise ValueError("bad index")
            results[scope][key] = a
    if (
        not (results["normal"]["first"] == 0).all()
        or not (results["reordered"]["first"] == n - 1).all()
    ):
        raise ValueError("wrong permutation")
    for key in ("first", "name", "lexical", "schema", "embedding", "removed", "erase"):
        assert np.array_equal(results["normal"][key], results["bad"][key])
    return results


def grade(run, bucket, j):
    y, n, single = labels(bucket, j)
    choices = checked(run["choices"], y, n)
    assert run["restored"] and run["outside_max"] <= 1e-8
    hit = {
        mode: {k: hits(a, y) for k, a in by_method.items()}
        for mode, by_method in choices.items()
    }
    counts = {
        name: {
            mode: {k: totals(v[keep]) for k, v in hs.items()}
            for mode, hs in hit.items()
        }
        for name, keep in [("primary", single), ("all", np.ones(len(y), bool))]
    }
    normal = hit["normal"]
    primary = normal["inside"][single]
    comparisons = {
        k: difference(primary, v[single]) for k, v in normal.items() if k != "inside"
    }
    variants = {
        mode: {k: difference(normal[k][single], hit[mode][k][single]) for k in NAMES}
        for mode in SCOPES[1:]
    }
    shifts = {
        mode: {
            k: int((choices[mode][k][single] != choices["normal"][k][single]).sum())
            for k in NAMES
        }
        for mode in SCOPES[1:]
    }
    stable = {k: totals((normal[k] & hit["reordered"][k])[single]) for k in NAMES}
    wins = all(
        v["gap"] > 0 and v["leave_min"] > 0
        for table in comparisons.values()
        for v in table.values()
    )
    return {
        "repeat": j,
        "primary": int(single.sum()),
        "all": len(bucket),
        "counts": counts,
        "comparisons": comparisons,
        "variants": variants,
        "changed_choices": shifts,
        "stable": stable,
        "pass_paired": wins,
        "external": run["outside_max"],
        "restoration": run["restored"],
    }


def score(source, upstream, results):
    groups = allocate(*read_sources(source, upstream))
    output = {tag: [] for tag in ("06", "17")}
    for i, raw in enumerate(results):
        assert i == raw["repeat"] and set(raw["runs"]) == set(output)
        for tag, reports in output.items():
            run = raw["runs"][tag]
            assert run["tag"] == tag
            reports.append(grade(run, groups[i], i))
    return output


if __name__ == "__main__":
    records = [json.loads(Path(f).read_bytes()) for f in sys.argv[3:]]
    assert len(records) == 2
    print(
        json.dumps(
            score(*sys.argv[1:3], records), sort_keys=True, allow_nan=False, indent=2
        )
    )
