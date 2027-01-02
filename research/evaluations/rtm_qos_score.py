"""Paired grading. Receives output from frozen policies after both replicates replay."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from rtm_qos_examples import samples

DIRECT = ("last", "median", "recent", "neighbor", "factor", "ridge")
METHODS = (
    *DIRECT,
    "inside",
    "late",
    "flat",
    "removed",
    "short",
    "unsplit",
    "reverse",
    "erase",
    "reference",
)
SCOPES = ("past", "fixed", "direct", "learned")
KEYS = ("first", "second", "both")


def valid(raw):
    present = np.isfinite(raw).all(1) & (raw > 0).all(1)
    tied = (raw[:, ::2] == raw[:, 1::2]).any(1)
    return present & ~tied, int((~present).sum()), int((present & tied).sum())


def accuracy(pred, y):
    x = (pred[:, ::2] <= pred[:, 1::2]) == (y[:, ::2] < y[:, 1::2])
    return np.column_stack((x, x.all(1)))


def totals(c):
    return {k: int(v) for k, v in zip(KEYS, c.sum(0), strict=True)}


def summary(pred, truth):
    if not len(pred):
        raise ValueError("no eligible examples")
    count = totals(accuracy(pred, truth))
    bounded = np.clip(pred, -30, 30)
    obs = np.abs(np.exp(bounded) - truth)
    return dict(
        **count,
        mae_seconds=float(np.mean(obs)),
        median_seconds=float(np.median(obs)),
        p95_seconds=float(np.quantile(obs, 0.95)),
        mae_log=float(np.mean(abs(pred - np.log(truth)))),
        clipped=int((bounded != pred).sum()),
        ties=int((pred[:, 0::2] == pred[:, 1::2]).sum()),
    )


def minimum(delta, cluster):
    _, indices = np.unique(cluster, return_inverse=True)
    return int(delta.sum() - np.bincount(indices, weights=delta).max())


def compare(hits, a, b, locations, blocks):
    diff = hits[a].astype(int) - hits[b].astype(int)
    out = {"left": a, "right": b}
    for i, key in enumerate(KEYS):
        d = diff[:, i]
        out[key] = {
            "gap": int(d.sum()),
            "gain": int((d > 0).sum()),
            "loss": int((d < 0).sum()),
            "leave_site_min": minimum(d, locations),
            "leave_time_min": minimum(d, blocks),
        }
    return out


def mean(x):
    return float(x.mean()) if len(x) else None


def partition(data, raw, ok, hits):
    masks = {
        "random": ~data["near"],
        "near": data["near"],
        "below20": (data["targets"] < 20.0).all(1),
        "stable": raw["drift"] < 0.6,
        "change": raw["drift"] >= 0.6,
    }
    return {
        name: {
            "n": int((ok & mask).sum()),
            "trust": mean(raw["trust"][ok & mask]),
            "audit_hit": mean(raw["hit"][ok & mask]),
            "counts": {k: totals(v[mask[ok]]) for k, v in hits.items()},
        }
        for name, mask in masks.items()
    }


def eligibility(comparisons):
    return all(
        min(
            against[k][f]
            for k in KEYS
            for f in ("gap", "leave_site_min", "leave_time_min")
        )
        > 0
        for against in comparisons
    )


def grade(data, r, repeat, digest):
    truth = data["targets"]
    ok, missing, tied = valid(truth)
    target = truth[ok]
    keys = [a + "_" + m for a in SCOPES for m in METHODS] + [
        "bad",
        "audited",
        "restored",
    ]
    assert all(r[k].shape == truth.shape and np.isfinite(r[k]).all() for k in keys)
    scores = {k: summary(r[k][ok], target) for k in keys}
    hits = {k: accuracy(r[k][ok], target) for k in keys}
    sites, blocks = data["site"][ok], data["time"][ok] // 4
    pairs = {}

    def add(a, b):
        key = a + "_vs_" + b
        pairs[key] = compare(hits, a, b, sites, blocks)
        return pairs[key]

    primary = [
        add("direct_inside", "direct_" + m)
        for m in METHODS
        if m not in ("inside", "reference")
    ]
    active = [add("learned_inside", v + "_inside") for v in ("fixed", "direct")]
    for m in METHODS:
        for a, b in (("direct", "past"), ("direct", "fixed"), ("learned", "direct")):
            add(a + "_" + m, b + "_" + m)
    for a, b in (("restored", "bad"), ("audited", "bad"), ("restored", "audited")):
        add(a, b)
    differences = 0
    maxerr = 0.0
    for a in SCOPES:
        x = r[a + "_inside"]
        y = r[a + "_reference"]
        maxerr = max(maxerr, float(np.max(abs(x - y))))
        differences += int(
            ((x[:, ::2] <= x[:, 1::2]) != (y[:, ::2] <= y[:, 1::2])).sum()
        )
    choices = int((r["outside_pick"] != r["learned_pick"]).any(1).sum())
    same = choices == 0 and differences == 0 and maxerr < 1e-8
    recovered = bool(
        r["restored_all"].all() and np.array_equal(r["restored"], r["learned_inside"])
    )
    split = partition(data, r, ok, hits)
    s, c = split["stable"]["trust"], split["change"]["trust"]
    return {
        "skipped_site_times": 24 * 16 - len(truth) // 8,
        "trust_change_minus_stable": None if s is None or c is None else c - s,
        "repeat": repeat,
        "raw_sha256": digest,
        "seed": int(r["counts"][0]),
        "train": int(r["counts"][1]),
        "n": len(truth),
        "eligible": int(ok.sum()),
        "missing": missing,
        "tied": tied,
        "sites": len(np.unique(sites)),
        "blocks": len(np.unique(blocks)),
        "scores": scores,
        "comparisons": pairs,
        "strata": split,
        "policy": {
            "probe_budget": 2,
            "missing_probes": {
                k: int((~np.isfinite(r[k + "_obs"])).sum()) for k in SCOPES[1:]
            },
            "same_probe_pair": int(
                (r["direct_pick"] == r["learned_pick"]).all(1).sum()
            ),
            "audit_hit": int(r["hit"][ok].sum()),
            "corruption_changed_probes": int(r["switch"][ok].sum()),
            "outside_policy_difference": choices,
            "max_log_error": maxerr,
            "rank_differences": differences,
        },
        "gates": {
            "prediction": eligibility(primary),
            "selection": eligibility(active),
            "reference": same,
            "corrected": pairs["audited_vs_bad"]["both"]["gap"] > 0,
            "restoration": recovered,
        },
    }


def score(response, folder, repeat):
    data = samples(response, repeat, False)
    raw = folder / ("ab"[repeat] + ".npz")
    with raw.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with np.load(raw, allow_pickle=False) as archive:
        return grade(data, dict(archive), repeat, digest)


if __name__ == "__main__":
    tensor = np.load(sys.argv[1], mmap_mode="r", allow_pickle=False)
    print(
        json.dumps(
            [score(tensor, Path(sys.argv[2]), j) for j in range(2)],
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
