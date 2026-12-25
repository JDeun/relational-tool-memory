"""Enumerate attainable signs before evaluating any synthetic target."""

import argparse
import json
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_fusegrid import families

REG = "86b0d4b54b81641535e6d602e3b84e6de9a5d11b"
KEYS = ("plain", "mean", "shrink", "joint")
META = {
    "registration": REG,
    "families": list(KEYS),
    "order": "bit 2*i+side",
    "panels": 680,
}


def panel():
    pairs = combinations_with_replacement(range(-2, 3), 2)
    return np.asarray(list(combinations_with_replacement(pairs, 3)), dtype=np.float32)


def capture(folder):
    scores = panel()
    packed = np.empty((len(scores), len(KEYS)), np.uint64)
    for i, row in enumerate(scores):
        table = families(row)
        packed[i] = [sum(1 << k for k in table[name]) for name in KEYS]
    io.save(folder / "fusegrid.json", META, {"scores": scores, "reachable": packed})


def bitmask(flags):
    return sum(1 << i for i, v in enumerate(flags.ravel().tolist()) if v)


def limits(masks, target, n):
    """Maxima for two distinct objectives, not necessarily the same rule."""
    hits = pairs = 0
    odd = ((1 << (2 * n)) - 1) // 3
    for candidate in masks:
        error = target ^ candidate
        hits = max(hits, 2 * n - error.bit_count())
        pairs = max(pairs, n - ((error | (error >> 1)) & odd).bit_count())
    return hits, pairs


def certificate(masks, target, n):
    """Smallest subset of the requested bits absent from the full sign table."""
    if target in masks:
        return ()
    for count in (1, 2, 3):
        for bits in combinations(range(2 * n), count):
            keep = sum(1 << k for k in bits)
            if all((target ^ candidate) & keep for candidate in masks):
                return bits
    raise ArithmeticError("Missing planar incompatibility certificate")


def blank():
    return {
        "cases": 0,
        "exact": [0] * 4,
        "bestHitsSum": [0] * 4,
        "bestPairsSum": [0] * 4,
        "witnessSize": [0] * 4,
        "strictInteriorHits": 0,
        "strictInteriorPairs": 0,
        "gainOverMeanPairs": 0,
        "maxGainOverMeanPairs": 0,
        "equalSpread": 0,
        "fixedMeanHitChange": [0] * 7,
        "fixedMeanPairChange": [0] * 7,
        "firstStrictHitGain": None,
    }


def update(group, row, table, target, all_same):
    n = len(row)
    hits, pairs = map(
        list, zip(*(limits(table[k], target, n) for k in KEYS), strict=True)
    )
    if hits[3] < max(hits) or pairs[3] < max(pairs):
        raise ArithmeticError("Improper nested families")
    same_width = len(set((row[:, 1] - row[:, 0]).tolist())) == 1
    if all_same and (
        pairs[3] != pairs[1]
        or hits[1] != 2 * pairs[1]
        or hits[3] > n + pairs[1]
        or (same_width and hits[3] != hits[1])
    ):
        raise ArithmeticError("Common-target theorem violated")
    fixed = bitmask(row > 0)
    pooled = bitmask(np.repeat(row.astype(float).sum(1) > 0, 2))
    if fixed not in table["plain"] or pooled not in table["mean"]:
        raise ArithmeticError("Missing fixed endpoint")
    base = limits((fixed,), target, n)
    mean = limits((pooled,), target, n)
    if all_same and mean[1] < base[1]:
        raise ArithmeticError("A fully correct pair was lost")
    group["cases"] += 1
    group["equalSpread"] += int(same_width)
    group["fixedMeanHitChange"][3 + mean[0] - base[0]] += 1
    group["fixedMeanPairChange"][3 + mean[1] - base[1]] += 1
    for j in range(4):
        group["exact"][j] += int(hits[j] == 2 * n)
        group["bestHitsSum"][j] += hits[j]
        group["bestPairsSum"][j] += pairs[j]
    from rtm_repair_memodaydory_fusegrid_check import witness

    bits = certificate(table["joint"], target, n)
    if bits != witness(row, target):
        raise ArithmeticError("Conflict certificate disagrees")
    group["witnessSize"][len(bits)] += 1
    if hits[3] > max(hits[:2]):
        group["strictInteriorHits"] += 1
        if group["firstStrictHitGain"] is None:
            group["firstStrictHitGain"] = {
                "scores": row.astype(int).tolist(),
                "target": target,
                "hits": hits,
                "pairs": pairs,
            }
    group["strictInteriorPairs"] += int(pairs[3] > max(pairs[:2]))
    group["gainOverMeanPairs"] += int(pairs[3] > pairs[1])
    group["maxGainOverMeanPairs"] = max(
        group["maxGainOverMeanPairs"], pairs[3] - pairs[1]
    )


def audit(folder, seal):
    from rtm_repair_memodaydory_fusegrid_check import verify

    path = folder / "fusegrid.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in META.items()) or set(raw) != {
        "scores",
        "reachable",
    }:
        raise ValueError("Wrong registered protocol")
    scores, packed = raw["scores"], raw["reachable"]
    if (
        scores.dtype != np.float32
        or scores.shape != (680, 3, 2)
        or not np.array_equal(scores.view(np.uint32), panel().view(np.uint32))
        or packed.dtype != np.uint64
        or packed.shape != (680, 4)
    ):
        raise ValueError("Invalid panel capture")
    stats = [blank() for _ in range(4)]
    for row, encoded in zip(scores, packed, strict=True):
        table = {
            key: tuple(j for j in range(64) if (int(item) >> j) & 1)
            for key, item in zip(KEYS, encoded, strict=True)
        }
        if not verify(row, table):
            raise ArithmeticError("Unverified predictions")
        for target in range(64):
            conflicts = ((target ^ (target >> 1)) & 21).bit_count()
            update(stats[conflicts], row, table, target, conflicts == 0)
    if [s["cases"] for s in stats] != [5440, 16320, 16320, 5440]:
        raise ArithmeticError("Missing panel assignments")
    return {**META, "seal": seal, "byConflictCount": stats, "verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "audit"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal", nargs="?")
    args = parser.parse_args()
    if args.action == "capture" and args.seal is None:
        capture(args.folder)
    elif args.action == "audit" and args.seal:
        print(
            json.dumps(audit(args.folder, args.seal), sort_keys=True, allow_nan=False)
        )
    else:
        parser.error("Use a seal only for audit")
