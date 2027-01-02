"""Describe paired errors after primary scoring, by language and by situation."""

import argparse
import json
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_mistake_prepare import design
from rtm_repair_memodaydory_replicate import CONFIG
from rtm_repair_memodaydory_sentinelscore import endpoints


def compare(scores, yes, layout, c):
    if (
        scores.ndim != 4
        or scores.shape[1:] != (8, 4, 2)
        or not np.isfinite(scores).all()
        or yes.dtype != np.bool_
        or yes.shape != scores.shape[1:]
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
        or not 0 <= c < len(scores)
    ):
        raise ValueError("Expected paired score and target arrays")
    sorted_pairs = np.argsort(layout.ravel())
    s = scores.reshape(len(scores), 32, 2)[:, sorted_pairs].reshape(
        len(scores), 8, 2, 2, 2
    )
    target = yes.reshape(32, 2)[sorted_pairs].reshape(8, 2, 2, 2)
    np.testing.assert_array_equal(target[:, :, 0], target[:, :, 1])
    conflict = target[:, :, 0, 0] != target[:, :, 0, 1]
    np.testing.assert_array_equal(conflict.sum(1), 1)
    right = (s > 0) == target
    fix = right[c] & ~right
    hurt = right & ~right[c]

    def split(x):
        return np.stack(
            [x[:, mask].sum((1, 3)) for mask in (conflict, ~conflict)], axis=1
        )

    gains = split(fix)
    losses = split(hurt)
    delta = fix.sum((2, 3, 4)) - hurt.sum((2, 3, 4))
    different = ((s > 0) != (s[c] > 0)).sum((1, 2, 3, 4))
    hits = right.sum((1, 2, 3, 4))
    np.testing.assert_array_equal(delta.sum(-1), hits[c] - hits)
    np.testing.assert_array_equal((gains + losses).sum((1, 2)), different)
    np.testing.assert_array_equal((gains - losses).sum((1, 2)), delta.sum(1))
    return {
        "fixed": gains.tolist(),
        "lost": losses.tolist(),
        "changed": different.tolist(),
        "netPerSituation": delta.tolist(),
        "hits": hits.tolist(),
    }


def report(folder, digest):
    if not (folder / "breakdown.json").is_file():
        raise ValueError("Complete primary and resource checks first")
    info = json.loads((folder / "breakdown.json").read_text())
    if not info["verified"] or info["seal"] != digest:
        raise ValueError("Unexpected post-seal resource check")
    arms, scores, yes, _ = endpoints(folder, digest)
    panel, c = (0, 11) if len(arms) == 14 else (1, 12)
    stem, _, _, seed, _ = CONFIG[panel]
    if len(arms) != (14, 17)[panel] or info["study"] != stem or info["candidate"] != c:
        raise ValueError("Unknown reader")
    result = compare(scores, yes, design(seed)[1], c)
    primary = json.loads((folder / "scores.json").read_text())
    np.testing.assert_array_equal(result["hits"], primary["hits"])
    net = np.array(result["fixed"]) - np.array(result["lost"])
    for field, axis in (("language", 1), ("byType", 2)):
        a = np.array(primary[field])
        np.testing.assert_array_equal(a[c] - a, net.sum(axis))
    return {
        "source": digest,
        "verified": True,
        "arms": list(arms),
        "candidate": c,
        "layout": "candidate relative to each reference. fixed and lost axes: reference, conflict/invariant, English/Korean.",
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("digest")
    a = p.parse_args()
    print(json.dumps(report(a.folder, a.digest), allow_nan=False, sort_keys=True))
