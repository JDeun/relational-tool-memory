"""Replay a shared one-row suffix policy on three retired paired panels only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import design, targets
from rtm_repair_memodaydory_recall import SOURCES
from rtm_repair_memodaydory_suffix_check import verify

PRIOR = "45d0844eb1d3912d9ab60f1b3c475c6c3529d8359338c576d0ea6e2765caffec"
META = {
    "registration": "9898bda10f0dbe1b389b43c1037b7af74527f22b",
    "panels": [list(p) for p in SOURCES],
    "relation": PRIOR,
    "sourceArms": [2, 8],
    "probeArm": 8,
    "threshold": 0.25,
    "strategies": ["stronger", "weaker", "first", "second"],
    "prefix": 43,
    "suffix": 9,
}


def choose(z, probe):
    """Route before reading any final margin or target."""
    if (
        z.ndim != 1
        or not z.size
        or z.dtype != np.float64
        or probe.dtype != np.float32
        or probe.shape != (z.size, 2)
        or not np.isfinite(z).all()
        or not np.isfinite(probe).all()
    ):
        raise ValueError("Invalid held-out relation or probe")
    a, b = np.abs(probe).T
    mask = (np.abs(z) >= 0.25) & (a != b)
    options = np.stack([a < b, a > b, np.zeros_like(mask), np.ones_like(mask)])
    return np.where(mask, options, -1).astype(np.int8)


def decode(z, chosen, full):
    """Never look up the omitted margin. Retain the original zero tie convention."""
    if (
        full.shape != (2, len(z), 2)
        or full.dtype != np.float32
        or chosen.shape != (4, len(z))
        or chosen.dtype != np.int8
        or not np.isin(chosen, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid routes or paired outcomes")
    pred = np.empty((2, 4, len(z), 2), dtype=bool)
    for j, arm in enumerate(chosen):
        abstain = arm < 0
        pred[:, j, abstain, :] = full[:, abstain, :] > 0
        i = np.flatnonzero(~abstain)
        kept = arm[i]
        bit = full[:, i, kept] > 0
        pred[:, j, i, kept] = bit
        pred[:, j, i, 1 - kept] = bit ^ (z[i] > 0)
    return pred


def cost(chosen, widths):
    """Tally fixed padded token-layers, not bytes or latency."""
    if (
        chosen.ndim != 2
        or chosen.shape[0] != 4
        or not chosen.shape[1]
        or chosen.shape[1] % 4
        or not np.isin(chosen, [-1, 0, 1]).all()
        or not ((chosen >= 0) == (chosen[0] >= 0)).all()
        or widths.shape != (chosen.shape[1] // 4, 8)
        or widths.dtype != np.int64
        or (widths <= 0).any()
        or (widths > 2**20).any()
    ):
        raise ValueError("Invalid shared routing or batch lengths")
    width = widths.max(axis=1)
    kept = 8 - (chosen[0] >= 0).reshape(-1, 4).sum(axis=1)
    return np.stack((width, kept, width * 8 * 52, width * (8 * 43 + kept * 9)), axis=1)


def inputs():
    history = io.load(io.ROOT / "rtm-dory2-recall-0aded71f4/recall.json", PRIOR)
    z, ref = history["held"], history["ref"]
    if z.shape != (96,) or ref.shape != (96, 6):
        raise ValueError("Invalid archived fold assignments")
    scores, probes, lengths = [], [], []
    for i, (key, seed, sha) in enumerate(SOURCES):
        path = io.ROOT / ("rtm-dory2-cpu-" + key) / (key.split("-")[0] + ".json")
        raw = io.load(path, sha)
        meta = json.loads(path.read_text())
        if (
            meta["diag"][0] != "probe"
            or meta["arms"][2] != "brief"
            or meta["arms"][8] != "never"
            or meta["trace"][1] != 8
            or meta["layer"] != 42
            or meta["loops"] != 1
            or raw["early"][1].any()
        ):
            raise ValueError("Mismatched pre-write endpoint")
        layout = design(seed)[1].ravel()
        row = np.arange(32)
        expected = np.stack(
            [
                row * 0 + i,
                row // 4,
                row % 4,
                8 * i + layout // 4,
                layout // 2 % 2,
                layout % 2,
            ],
            axis=1,
        )
        if not np.array_equal(expected, ref[32 * i : 32 * i + 32]):
            raise ValueError("Mismatched relation references")
        scores.append(raw["scores"][[2, 8]].reshape(2, 32, 2))
        probes.append(raw["diag"][1, ..., 0].reshape(32, 2))
        lengths.append(raw["briefLengths"])
    return (
        z,
        ref,
        np.concatenate(probes),
        np.concatenate(scores, axis=1),
        np.concatenate(lengths),
    )


def compute():
    z, ref, probe, full, widths = inputs()
    chosen = choose(z, probe)
    return {
        "ref": ref,
        "chosen": chosen,
        "pred": decode(z, chosen, full),
        "budget": cost(chosen, widths),
    }


def summarize(yes, z, full, pred, chosen, ref, budget):
    groups = ref[:, 3]

    def rows(m):
        bits = np.concatenate([(full > 0)[:, None], pred], axis=1)
        good = bits[:, :, m] == yes[m]
        old = good[:, :1]
        hits = good.sum((2, 3))
        both = good.all(-1).sum(-1)
        return {
            "pairs": int(m.sum()),
            "omitted": int((chosen[0, m] >= 0).sum()),
            "hits": hits.tolist(),
            "both": both.tolist(),
            "fixed": (good & ~old).sum((2, 3)).tolist(),
            "lost": (~good & old).sum((2, 3)).tolist(),
        }

    all_rows = rows(groups >= 0)
    group_rows = [rows(groups == j) for j in range(24)]
    criteria = []
    for k in ("hits", "both"):
        counts = np.array(all_rows[k])
        diff = counts[:, 1] - counts[:, 0]
        left = np.stack([counts - np.array(r[k]) for r in group_rows])
        criteria.append(
            {
                "metric": k,
                "gain": diff.tolist(),
                "minimumWithoutOne": (left[:, :, 1] - left[:, :, 0])
                .min(axis=0)
                .tolist(),
            }
        )
    skipped = chosen[0] >= 0
    same = ((z > 0) == (yes[:, 0] ^ yes[:, 1])) & skipped
    retained = np.where(chosen[0] < 0, 0, chosen[0])
    matched = np.take_along_axis((full > 0) == yes, retained[None, :, None], axis=-1)[
        ..., 0
    ]
    if not np.all((pred[:, 0, same] == yes[same]).sum(-1) == 2 * matched[:, same]):
        raise ArithmeticError("Inconsistent orientation counts")
    return {
        "all": all_rows,
        "perGroup": group_rows,
        "checks": criteria,
        "noninferiorCounts": bool(
            skipped.any()
            and all(min(r["gain"] + r["minimumWithoutOne"]) >= 0 for r in criteria)
        ),
        "panels": [rows(ref[:, 0] == j) for j in range(3)],
        "categories": [rows(ref[:, 4] == j) for j in range(2)],
        "languages": [rows(ref[:, 5] == j) for j in range(2)],
        "skipByRelation": [rows(skipped & ((z > 0) == v)) for v in (False, True)],
        "mistakenRelation": int((skipped & ~same).sum()),
        "wrongRetainedWhenRelationRight": (same & ~matched).sum(axis=1).tolist(),
        "retainedRows": budget[:, 1].tolist(),
        "tokenLayers": budget[:, 2:].sum(axis=0).tolist(),
        "maxRows": int(budget[:, 1].max()),
    }


def score(folder, digest):
    path = folder / "suffix.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Changed protocol")
    z, ref, probe, full, widths = inputs()
    yes = np.concatenate([targets(seed)[0].reshape(32, 2) for _, seed, _ in SOURCES])
    if not np.array_equal(ref, raw["ref"]) or not verify(
        z, probe, full, raw["chosen"], raw["pred"], yes
    ):
        raise ValueError("Independent audit failed")
    # Recount each layer, batch, pair and row without using the cost formula.
    for b, width in enumerate(widths):
        keep = raw["chosen"][0, 4 * b : 4 * b + 4]
        live = [
            sum(2 if layer <= 42 or k == -1 else 1 for k in keep) for layer in range(52)
        ]
        check = [
            max(width),
            live[-1],
            max(width) * 8 * len(live),
            max(width) * sum(live),
        ]
        if not np.array_equal(raw["budget"][b], check):
            raise ValueError("Unreconciled token-layer budget")
    return {
        "seal": digest,
        **summarize(yes, z, full, raw["pred"], raw["chosen"], ref, raw["budget"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seal")
    args = p.parse_args()
    if args.seal:
        print(
            json.dumps(score(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
    else:
        io.save(args.folder / "suffix.json", META, compute())
