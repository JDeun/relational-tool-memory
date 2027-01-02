"""Recheck conditional early exits after a single bilingual source correction."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_axis_revise as revision
import rtm_repair_memodaydory_axis_stability as routing
import rtm_repair_memodaydory_compass as base

REG = "10c292d33b22ca6cb32a5afefc03e565f2cd96f0"
REVISIONS = "1c13cefb40204f8a103d4890d34b3c601a0e5122a06ea815ac363dad3f023d7d"
REFERENCE = "54739ae735c1d58ec2fab45d83dd3eb92e5b806dbad5f8a399f57e197999747d"
META = {
    "registration": REG,
    "revisions": REVISIONS,
    "axis": REFERENCE,
    "fold": "panel",
    "policies": ["relay", "centered", "noFlip", "always"],
    "primary": 2,
    "threshold": 0.25,
    "variantsPerPanel": 273,
    "scope": "prior sensitivity, not production costs",
}


def inputs():
    old = io.load(io.ROOT / "rtm-dory2-revise-ab7aec451/revise.json", REVISIONS)
    prior = io.load(io.ROOT / "rtm-dory2-axis-panel-6e9681159/axis.json", REFERENCE)
    h, ref, _, full, widths = base.inputs()
    for a, b in (
        (ref, old["ref"]),
        (ref, prior["ref"]),
        (old["o"][0], prior["orientation"]),
        (old["z"][0], prior["z"]),
    ):
        if not np.array_equal(a, b):
            raise ValueError("Misaligned source order or heads")
    if old["z"].shape != (273, 96) or old["manifest"].shape != (3, 273, 2):
        raise ValueError("Unexpected revisions")
    return old, prior, h, ref, full, widths


def fold_inputs(i, old, h, ref):
    test, train, yes = base.train_fold(h, ref, i)
    args = train, h[test], yes, ref[~test, 3], ref[~test, 4], old["z"][:, test]
    return test, args


def capture():
    old, prior, h, ref, full, widths = inputs()
    p = np.empty((273, 96), np.float64)
    restored = np.empty((3, 273), bool)
    for i in range(3):
        held, args = fold_inputs(i, old, h, ref)
        record = revision.stress(*args)
        if not np.array_equal(record["manifest"], old["manifest"][i]):
            raise ArithmeticError("Unhandled revision order")
        p[:, held] = record["p"]
        restored[i] = record["restored"]
    if not np.array_equal(p[0], prior["p"][2]):
        raise ArithmeticError("Original direction scores changed")
    traces = routing.routes(old["z"], old["o"], p)
    flags = traces["choices"]
    pred = np.where(flags[None], traces["early"][0], full[:, None] > 0)
    work = (8 * 43 + 9 * (~flags).reshape(4, -1, 8).sum(-1)) * widths.max(1)
    return {
        "p": p,
        "restored": restored,
        "ref": ref,
        "manifest": old["manifest"],
        **traces,
        "pred": pred,
        "work": work,
    }


def transitions(raw, index):
    panel = raw["ref"][index, 0]
    m = raw["manifest"][panel]
    same = raw["restored"][panel]
    sources = raw["source"][:, index]
    decisions = raw["early"][:, index]
    active = sources != 0
    opposite = active & (decisions != decisions[0])
    selected = (sources == 3).all(axis=1)
    if not (same.sum() == 17 and selected[same].all() and not opposite[same].any()):
        raise ArithmeticError("Failed original pair restoration")
    report = {}
    for name, mask in (("delete", m[:, 1] == -1), ("change", (m[:, 1] >= 0) & ~same)):
        flipped = opposite[mask].any(axis=1)
        abstain = (~active[mask]).any(axis=1)
        via = (active[mask] & (sources[mask] != 3)).any(axis=1)
        groupids = m[mask, 0]
        report[name] = {
            "variants": int(mask.sum()),
            "conflict": int(flipped.sum()),
            "abstain": int(abstain.sum()),
            "otherSource": int(via.sum()),
            "pairRead": int(selected[mask].sum()),
            "oppositeGroups": np.unique(groupids[flipped]).tolist(),
            "abstentionGroups": np.unique(groupids[abstain]).tolist(),
        }
    return {"pair": int(index), "situation": int(raw["ref"][index, 3]), **report}


def evaluate(raw, yes):
    flags, pred, work = raw["choices"], raw["pred"], raw["work"]
    extra = flags & ~flags[0]
    if not np.array_equal(extra[..., 0], extra[..., 1]) or not np.all(
        (flags[3] <= flags[2]) & (flags[2] <= flags[1]) & (flags[0] <= flags[3])
    ):
        raise ArithmeticError("Invalid original policy coverage")
    good = pred == yes
    counts = extra[:, :, 0].sum(1)
    hits = good.sum((2, 3))
    both = good.all(-1).sum(2)
    saved = work.sum(-1)
    lost = (good[:, 1:2] & ~good).sum((2, 3))
    fixed = (~good[:, 1:2] & good).sum((2, 3))
    accepted = bool(
        counts[1] > 0
        and 2 * counts[2] >= counts[1]
        and (hits[:, 2] >= hits[:, 1]).all()
        and (both[:, 2] >= both[:, 1]).all()
        and saved[2] < saved[0]
    )
    return {
        "additionalPairs": counts.tolist(),
        "hits": hits.tolist(),
        "both": both.tolist(),
        "tokenLayers": saved.tolist(),
        "lost": lost.tolist(),
        "fixed": fixed.tolist(),
        "retention": accepted,
        "sameAsUnfiltered": bool(np.array_equal(flags[2], flags[1])),
        "pairs": [transitions(raw, j) for j in np.flatnonzero(extra[1, :, 0])],
    }


def score(path, seal):
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in META.items()):
        raise ValueError("Unexpected protocol")
    copy = capture()
    if set(raw) != set(copy) or any(
        x.shape != raw[k].shape
        or x.dtype != raw[k].dtype
        or x.tobytes() != raw[k].tobytes()
        for k, x in copy.items()
    ):
        raise ArithmeticError("Capture changed")
    old, prior, h, ref, full, widths = inputs()
    audits = []
    for i in range(3):
        held, args = fold_inputs(i, old, h, ref)
        fold = {
            "p": raw["p"][:, held],
            "restored": raw["restored"][i],
            "manifest": raw["manifest"][i],
        }
        audits.append(revision.audit(*args, fold))
        for k in ("source", "early"):
            sub = raw[k][:, held]
            if not (sub[fold["restored"]] == sub[0]).all():
                raise ArithmeticError("Failed recovery")
    if not routing.verify(old["z"], old["o"], raw["p"], raw):
        raise ArithmeticError("Independent routing check failed")
    for j, arm in enumerate((0, 2)):
        for key in ("choices", "work", "pred"):
            expected = prior["stop" if key == "choices" else key][2]
            a, b = (
                (raw[key][:, j], expected[:, arm])
                if key == "pred"
                else (raw[key][j], expected[arm])
            )
            if not np.array_equal(a, b):
                raise ArithmeticError("Baseline changed")
    for j, mask in enumerate(raw["choices"]):
        for b, row in enumerate(widths):
            n = int((~mask[4 * b : 4 * b + 4]).sum())
            if raw["work"][j, b] != max(row) * sum(
                8 if layer <= 42 else n for layer in range(52)
            ):
                raise ArithmeticError("Token budget mismatch")
        if not np.array_equal(
            raw["pred"][:, j], np.where(mask, raw["early"][0], full > 0)
        ):
            raise ArithmeticError("Non-original decision")
    yes = np.concatenate(
        [base.targets(seed)[0].reshape(32, 2) for _, seed, _ in base.SOURCES]
    )
    return {
        "registration": REG,
        "seal": seal,
        "reproduced": True,
        "audits": audits,
        **evaluate(raw, yes),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if args.stage == "collect":
        if args.seal or args.path.exists() or args.path.with_suffix(".npz").exists():
            raise ValueError("Require new output")
        args.path.parent.mkdir(exist_ok=True, parents=True)
        io.save(args.path, META, capture())
    elif args.seal:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
    else:
        parser.error("Expected a manifest seal")
