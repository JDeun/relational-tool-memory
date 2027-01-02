"""Grade frozen tool edits, replay budgets and distinguish exact from approximate."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from rtm_kv_tools import cases

SPARSE = ("nearest", "random", "delta", "linked", "removed", "reverse")
NAMES = ("old", "full", "prefix", *SPARSE, "direct")
COUNTS = ("related", "other", "both", "match")
BLOCKS = (6, 9, 12)
STRICT = 0.0001


def truth(c, p, full):
    a, b = [
        p[c["order"].index(i)] == c["target"][c["order"].index(i)] for i in range(2)
    ]
    return np.array([a, b, a and b, p == full], dtype=int)


def count(hits):
    return {k: int(v) for k, v in zip(COUNTS, hits.sum(0), strict=True)}


def diff(a, b):
    d = a - b
    return {
        k: {
            "gain": int((v > 0).sum()),
            "loss": int((v < 0).sum()),
            "gap": int(v.sum()),
            "leave_one_min": int(v.sum() - v.max()),
        }
        for k, v in zip(COUNTS, d.T, strict=True)
    }


def schedule(r):
    t = r["n"] - r["start"]
    if not r["edit"]:
        assert not r["route"] and not r["patch"] and r["old_n"] == r["n"]
        return 0
    assert r["n"] == r["old_n"] and t >= 5
    options = set(range(r["start"] + 1, r["n"] - 3))
    assert len(options) == t - 4 and set(r["route"]) == set(SPARSE)
    for name, stages in r["route"].items():
        parent = options
        for div, picks in zip((2, 4, 8), stages, strict=True):
            assert picks == sorted(set(picks))
            assert set(picks) <= parent and len(picks) == math.ceil(len(options) / div)
            if name == "nearest":
                assert picks == sorted(options)[: len(picks)]
            parent = set(picks)
    assert len(r["outside_error"]) == 3 and max(r["outside_error"]) <= 1e-8
    return t + sum(
        n * (4 + math.ceil(len(options) / d))
        for n, d in zip(BLOCKS, (2, 4, 8), strict=True)
    )


def budgets(raw, edits):
    width = raw["kv_bytes_per_row"]
    assert len(set(width)) == 1 and len(width) == raw["layers"] == 28
    slot = width[0]
    head = raw["hidden"] * 3 * 4
    full = prefix = sparse = 0
    for r in edits:
        k = schedule(r)
        f = r["n"] * 28
        p = (r["n"] - r["start"]) * 28
        assert all(r["patch"][name] == k * slot + head for name in SPARSE)
        assert r["patch"]["prefix"] == p * slot + head
        assert (
            r["patch"]["full"] == head
        )  # only final rows are journalled on full rerun
        full += f
        prefix += p
        sparse += k
    return {
        "full": full,
        "prefix": prefix,
        "sparse": sparse,
        "prefix_patch_bytes": prefix * slot + len(edits) * head,
        "sparse_patch_bytes": sparse * slot + len(edits) * head,
        "old_cache_kv_bytes": sum(r["old_n"] for r in edits) * 28 * slot,
        "slot": slot,
        "calibration_per_backbone": sum(sum(pair) for pair in raw["calibration"]) * 28,
    }


def check_answers(row):
    for name in NAMES:
        if name == "direct":
            continue
        margin = row["margins"][name]
        assert len(margin) == 3 and np.isfinite(margin).all()
        a = int(margin[0] > 0)
        assert row["predictions"][name] == [a, int(margin[a + 1] > 0)]


def route_comparison(r, other):
    edits = r["route"]
    return sum(
        k * len(set(a) - set(b))
        for k, a, b in zip(BLOCKS, edits["linked"], edits[other], strict=True)
    )


def grade(raw, repeat):
    group = raw["rows"][16 * repeat : 16 * (repeat + 1)]
    assert [r["index"] for r in group] == list(range(16))
    expected = cases(repeat)
    yes = np.array([bool(c["error"]) for c in expected])
    assert int(yes.sum()) == 8
    selected = [row for row in group if row["edit"]]
    for row, c in zip(group, expected, strict=True):
        assert row["repeat"] == repeat and row["edit"] == c["error"]
        check_answers(row)
        if not row["edit"]:
            assert schedule(row) == 0
    budget = budgets(raw, selected)
    budget["initial_all"] = sum(r["old_n"] for r in group) * 28
    budget["calls"] = {
        k: sum(c["calls"][k] for c in expected) for k in ("observed", "check", "target")
    }
    hits = {}
    scores = {}
    for k in NAMES:
        hits[k] = np.stack(
            [
                truth(c, r["predictions"][k], r["predictions"]["full"])
                for c, r in zip(expected, group, strict=True)
            ]
        )
        scores[k] = {
            "all": count(hits[k]),
            "edits": count(hits[k][yes]),
            "unchanged": count(hits[k][~yes]),
        }
    changes = {}
    for name in NAMES:
        if name != "linked":
            changes[name] = {
                "edits": diff(hits["linked"][yes], hits[name][yes]),
                "all": diff(hits["linked"], hits[name]),
            }
    verify = {
        name: diff(hits[name][yes], hits["old"][yes]) for name in NAMES if name != "old"
    }
    positions = {
        name: {
            "different": sum(route_comparison(r, name) > 0 for r in selected),
            "switched": sum(route_comparison(r, name) for r in selected),
        }
        for name in SPARSE
        if name != "linked"
    }
    fallback = raw["length"][repeat]
    check_answers(fallback)
    t = (fallback["n"] - fallback["start"]) * 28
    assert fallback["n"] != fallback["old_n"] and fallback["repeat"] == repeat
    assert all(
        fallback["patch"][k] == t * budget["slot"] + raw["hidden"] * 12
        for k in (*SPARSE, "prefix")
    )
    numerical = {
        "global_layers_max": np.max(raw["exact_error"], axis=0).tolist(),
        "hf_max": max(raw["hf_error"]),
        "logit_max": max(r["logit_error"] for r in [*selected, fallback]),
        "vocab_argmax_differences": sum(
            r["argmax_diff"] for r in [*selected, fallback]
        ),
        "first_kv_max": max(r["first"]["suffix_kv_error"] for r in selected),
        "first_attention_min": min(r["first"]["attention_change"] for r in selected),
        "outside_max": max(max(r["outside_error"]) for r in selected),
    }
    check = (
        max(
            numerical["global_layers_max"]
            + [numerical["hf_max"], numerical["logit_max"]]
        )
        <= STRICT
    )
    fallback_ok = fallback["predictions"]["full"] == fallback["predictions"]["prefix"]
    return {
        "repeat": repeat,
        "scores": scores,
        "changes": changes,
        "versus_old": verify,
        "route_difference": positions,
        "budget": budget,
        "checks": numerical,
        "length": {
            "match": fallback_ok,
            "full": fallback["n"] * 28,
            "prefix": t,
            "extra": fallback["n"] - fallback["old_n"],
        },
        "gates": {
            "exact": check and fallback_ok and scores["prefix"]["all"]["match"] == 16,
            "recovery": all(
                changes[k]["edits"]["match"]["gap"] > 0 for k in ("removed", "delta")
            ),
            "actual": all(
                min(delta["all"][k]["gap"], delta["all"][k]["leave_one_min"]) > 0
                for delta in changes.values()
                for k in COUNTS[:3]
            ),
        },
    }


def score(records):
    out = {}
    for tag, r in zip(("06", "17"), records, strict=True):
        assert r["tag"] == tag and len(r["rows"]) == 32 and len(r["length"]) == 2
        assert (
            len(r["exact_error"]) == len(r["hf_error"]) == 28
            and len(r["calibration"]) == 8
        )
        out[tag] = [grade(r, j) for j in range(2)]
    return out


if __name__ == "__main__":
    reports = score([json.loads(Path(p).read_bytes()) for p in sys.argv[1:]])
    print(json.dumps(reports, allow_nan=False, indent=2, sort_keys=True))
