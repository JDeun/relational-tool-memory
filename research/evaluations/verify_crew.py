"""Verify all sealed branches. The exhaustive utility check does not call the planner."""

import hashlib
import json
import lzma
from itertools import product
from pathlib import Path

import numpy as np
from crew_score import cross, score
from crew_world import reference, test_world

DIGEST = {
    "a": "4ee7087ba6ee348f2cc1e24811f35835c634a690b2ba597d329dac1d6bcafd7c",
    "b": "a197b74746c16b3cc9ded1809b1c2e1f514aa930586dfe19a176ea97f96edaf1",
}
ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-crew-492"
ARCH = ("qwen", "gemma")
CONTROLS = ("off", "negative", "late", "hold", "refit", "bare")
METRICS = ("first", "second", "both", "net")
SUBSETS = ("all", "omit0", "omit1", "omit2", "omit3")


def exhaustive(entry, costs):
    """Enumerate 192 reachable trees and validate optimality of the first action."""
    r, y, z = (np.asarray(entry[k]) for k in ("r", "y", "z"))
    best = []
    for a in range(3):
        total = []
        for u in (0, 1):
            v = []
            for f, g0, g1 in product((0, 1), repeat=3):
                e = np.zeros(len(costs))
                for p, g in enumerate((g0, g1)):
                    win = float(f != p)
                    q = z[:, a, u, p, f]
                    t = y[:, a, u]
                    e += (t if p else 1 - t) * (
                        win + (1 + win) * (q if not g else 1 - q)
                    )
                v.append(e)
            total.append(np.stack(v, axis=1))
        # At each R there are eight deterministic continuations.
        all_trees = (1 - r[:, a, None, None]) * total[0][:, :, None] + r[
            :, a, None, None
        ] * total[1][:, None, :]
        best.append(all_trees.max(axis=(1, 2)) - costs[:, a])
    best = np.stack(best, axis=1)
    a = np.array(entry["trace"])[:, 0]
    assert np.all(best.max(1) - best[np.arange(len(a)), a] < 1e-8)


def compare(payload, scores, arch):
    methods = payload["methods"]
    key = arch + "_inside"
    base = methods[key]
    x = np.array(base["trace"])
    ok = (x[:, 2] != x[:, 3]) & (x[:, 4] != x[:, 5])
    paid = np.array(payload["costs"])
    ix = np.arange(len(x))

    def rewards(t):
        i = (t[:, 2] != t[:, 3]).astype(int)
        j = (t[:, 4] != t[:, 5]).astype(int)
        return i + j + i * j - paid[ix, t[:, 0]]

    diffs = {}
    alternatives = ["direct"] + [arch + "_" + s for s in CONTROLS]
    for name in alternatives:
        alt = methods[name]
        t = np.array(alt["trace"])
        other = (t[:, 2] != t[:, 3]) & (t[:, 4] != t[:, 5])
        gain = rewards(x) - rewards(t)
        se = gain.std(ddof=1) / len(t) ** 0.5
        diffs[name] = {
            "won": int((ok & ~other).sum()),
            "lost": int((~ok & other).sum()),
            "initial_changes": int((x[:, 0] != t[:, 0]).sum()),
            "same_opening": int((x[:, 0] == t[:, 0]).sum()),
            "changed_first_same_opening": int(
                ((x[:, 0] == t[:, 0]) & (x[:, 2] != t[:, 2])).sum()
            ),
            "changed_last_same_prefix": int(
                ((x[:, :4] == t[:, :4]).all(1) & (x[:, 4] != t[:, 4])).sum()
            ),
            "net_mean": float(gain.mean()),
            "interval": [float(gain.mean() + q * se) for q in (-1.96, 1.96)],
        }
    frozen = methods[arch + "_hold"]
    assert base["r"] == frozen["r"] and base["y"] == frozen["y"]
    a, r, f, y, _g, _z = x.T
    effect = np.array(base["z"])[ix, a, r, y, f] - np.array(frozen["z"])[ix, a, r, y, f]
    # Fix the initial intervention and the first assignment so observations are identical.
    mixed = {
        k: cross(payload, key, k, True)["all"]
        for k in (arch + "_hold", "direct", arch + "_refit")
    }
    fixed = {k: cross(payload, k, key, False) for k in ("direct", arch + "_refit")}
    reverse = cross(payload, key, "direct", False)
    gaps = {
        s: {
            metric: scores[key][s][metric]
            - max(scores[m][s][metric] for m in alternatives)
            for metric in METRICS
        }
        for s in SUBSETS
    }
    return {
        "paired": diffs,
        "feedback": {
            "same_history_z_difference": int((abs(effect) > 1e-6).sum()),
            "mean_abs_z": float(abs(effect).mean()),
        },
        "fixed_first": mixed,
        "fixed_opening": fixed,
        "internal_opening_direct_read": reverse,
        "margins": gaps,
        "strict": all(v > 0 for s in gaps.values() for v in s.values()),
    }


def audit(split):
    raw = (ROOT / (split + ".json.xz")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST[split]
    payload = json.loads(lzma.decompress(raw))
    e = test_world(split)
    assert payload["split"] == split
    assert np.array_equal(np.bincount(e.group), [128] * 4)
    assert set(e.span.tolist()) == {0, 2, 4, 6, 8}
    for k, v in vars(e).items():
        assert np.array_equal(payload[k], v)
    for k, v in zip(
        ("r", "y", "z"), reference(e.start, e.group, 0.55, 0.84), strict=True
    ):
        assert np.array_equal(payload["oracle"][k], v)
        assert payload["methods"]["oracle"][k] == payload["oracle"][k]
    scores = score(payload)
    assert set(scores) == {"direct", "oracle"} | {
        a + "_" + s for a in ARCH for s in ("inside", *CONTROLS)
    }
    for key, entry in payload["methods"].items():
        exhaustive(entry, e.costs)
        if key != "oracle":
            for change in ("edit", "undo", "redo"):
                exhaustive(entry[change], e.costs)
        for s, m in scores[key].items():
            assert m["watch"] + m["check"] + m["handoff"] == m["cases"]
            assert m["expected"] <= scores["oracle"][s]["expected"] + 1e-6
            assert (
                abs(m["net"] - m["first"] - m["second"] - m["both"] + m["cost"]) < 1e-6
            )
    return {
        "scores": scores,
        "backbones": payload["backbones"],
        "comparison": {a: compare(payload, scores, a) for a in ARCH},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {tag: audit(tag) for tag in DIGEST},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
