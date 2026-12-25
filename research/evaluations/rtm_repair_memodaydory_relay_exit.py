"""Replay confidence-based alternatives on retired cross-panel predictions only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_endpoint as early
from rtm_repair_memodaydory_relay_check import verify

META = {
    "registration": "fc6e69e0f62315ffbbc449eb85f4f4b66bcb526a",
    "witness": early.SOURCE,
    "baseline": "24d1d771d5eed2f2b8de646d0b6b47903bc66bab3a1a1ac5af6b0058511f0401",
    "fallback": [2, 8],
    "policies": ["individual", "transfer", "reverse", "copy", "force", "weakAgreement"],
    "primary": 1,
    "threshold": 0.25,
}


def masks(z, o):
    if (
        o.shape != (len(z), 2)
        or z.shape != (len(z),)
        or not z.size
        or z.dtype != np.float64
        or o.dtype != np.float64
        or not np.isfinite(o).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected paired finite held-out predictions")
    strong = np.abs(o) >= 0.25
    lone = (~strong) & strong[:, ::-1]
    supports = np.abs(z[:, None]) >= 0.25
    active = lone & supports
    sign = o > 0
    opposite = z[:, None] > 0
    agree = (
        ~strong.any(axis=1, keepdims=True)
        & supports
        & ((sign[:, 0:1] ^ sign[:, 1:]) == opposite)
    )
    share = sign[:, ::-1] ^ opposite
    direct = strong | active
    copy = strong | lone
    exitmask = np.stack((strong, direct, direct, copy, copy, direct | agree))
    fill = np.stack(
        (
            sign,
            np.where(active, share, sign),
            np.where(active, ~share, sign),
            np.where(lone, sign[:, ::-1], sign),
            np.where(lone, share, sign),
            np.where(active, share, sign),
        )
    )
    return exitmask, fill


def replay(z, o, full, widths):
    if (
        not len(z)
        or len(z) % 4
        or full.shape != (2, len(z), 2)
        or full.dtype != np.float32
        or not np.isfinite(full).all()
        or widths.dtype != np.int64
        or widths.shape != (len(z) // 4, 8)
        or not ((widths > 0) & (widths <= 2**20)).all()
    ):
        raise ValueError("Expected two complete reference paths with batch lengths")
    exits, fill = masks(z, o)
    pred = np.empty((2, 6, len(z), 2), bool)
    for r, stop in enumerate(exits):
        pred[:, r, stop] = fill[r, stop]
        pred[:, r, ~stop] = full[:, ~stop] > 0
    kept = (~exits).reshape(6, -1, 8).sum(-1)
    work = (8 * 43 + kept * 9) * widths.max(1)
    return {"pred": pred, "exitmask": exits, "kept": kept, "paddedTokenLayers": work}


def capture():
    raw, ref, _, full, widths = early.sources()
    return {"ref": ref, **replay(raw["z"], raw["orientation"], full, widths)}


def check_work(exits, kept, work, widths):
    for r, flags in enumerate(exits):
        for b, width in enumerate(widths):
            live = 8 - sum(int(x) for row in flags[4 * b : 4 * b + 4] for x in row)
            expected = sum(max(width) * (8 if j <= 42 else live) for j in range(52))
            if kept[r, b] != live or work[r, b] != expected:
                raise ValueError("Budget mismatch")
    return True


def split(z, o, yes, chosen):
    sign = o > 0
    other = np.abs(o[:, ::-1]) >= 0.25
    parity = (yes[:, 0] ^ yes[:, 1]) == (z > 0)
    transfer = chosen[1] & ~chosen[0]
    selected = (chosen[5] & ~chosen[1]).all(axis=1)
    if (transfer & ~other).any():
        raise ArithmeticError("Transfer without a source")
    anchor = sign[:, ::-1] == yes[:, ::-1]
    risk = np.zeros((2, 2), np.int64)
    np.add.at(
        risk,
        (
            np.broadcast_to(~parity[:, None], yes.shape)[transfer].astype(int),
            (~anchor[transfer]).astype(int),
        ),
        1,
    )
    return {
        "errorTable": risk.tolist(),
        "weakPairs": int(selected.sum()),
        "weakRelationMiss": int((selected & ~parity).sum()),
        "weakBothWrong": int((selected & (sign != yes).all(axis=1)).sum()),
        "weakWrongBits": int((sign[selected] != yes[selected]).sum()),
    }


def summarize(out, ref, yes, z, o):
    pred = out["pred"]
    keep = out["kept"]
    use = out["paddedTokenLayers"].sum(1)
    report = early.metrics(pred, yes, ref[:, 3] >= 0)
    deleted = [early.metrics(pred, yes, ref[:, 3] != j) for j in range(24)]
    worst = {}
    for key in ("hits", "both"):
        scores = np.array([u[key] for u in [report, *deleted]])
        worst[key] = (scores[:, :, 1] - scores[:, :, 0]).min(axis=0).tolist()
    allowed = bool(
        use[1] < use[0]
        and not np.asarray(report["lost"])[:, 1].any()
        and min(worst["hits"] + worst["both"]) >= 0
    )
    return {
        "all": report,
        "minimum": worst,
        "noLoss": allowed,
        "changes": [early.metrics(pred, yes, ref[:, 3] == j) for j in range(24)],
        "panels": [early.metrics(pred, yes, ref[:, 0] == j) for j in range(3)],
        "questionTypes": [early.metrics(pred, yes, ref[:, 4] == j) for j in range(2)],
        "languages": [early.metrics(pred, yes, ref[:, 5] == j) for j in range(2)],
        "kept": keep.sum(1).tolist(),
        "emptyBatches": (keep == 0).sum(1).tolist(),
        "tokenLayers": use.tolist(),
        "continuedDisagreement": (pred[0] != pred[1]).sum((1, 2)).tolist(),
        **split(z, o, yes, out["exitmask"]),
    }


def score(folder, seal):
    path = folder / "relay.json"
    meta = json.loads(path.read_text())
    out = io.load(path, seal)
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Unexpected protocol")
    raw, ref, _, full, widths = early.sources()
    previous = io.load(
        io.ROOT / "rtm-dory2-endpoint-efa6eef5a/endpoint.json", META["baseline"]
    )
    z, o = raw["z"], raw["orientation"]
    if (
        not np.array_equal(ref, out["ref"])
        or not np.array_equal(ref, previous["ref"])
        or not np.array_equal(previous["pred"][:, 4], out["pred"][:, 0])
        or not np.array_equal(previous["stop"][4], out["exitmask"][0])
        or not verify(z, o, full, out["exitmask"], out["pred"])
        or not check_work(
            out["exitmask"], out["kept"], out["paddedTokenLayers"], widths
        )
    ):
        raise ValueError("Unverified transfer")
    yes = np.concatenate(
        [
            early.prior.base.targets(seed)[0].reshape(32, 2)
            for _, seed, _ in early.prior.base.SOURCES
        ]
    )
    return {"seal": seal, **summarize(out, ref, yes, z, o)}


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
        io.save(args.folder / "relay.json", META, capture())
