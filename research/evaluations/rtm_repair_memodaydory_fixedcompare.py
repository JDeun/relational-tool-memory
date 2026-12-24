"""Fixed controls across sealed panels. Times stay within the panel of origin."""

import argparse
import json

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_cluster import compare

REG = "c3d90f4259e062467e753314d73b943161ad0557"
PANELS = {
    "mistake": (
        "db514a2a1",
        976902,
        "73a8f62f74c30347a49ac205670ab95fc35dcbb9ffc880df4418ded5e6acb1f0",
    ),
    "boundwrite": (
        "f154c418f",
        977101,
        "313ba0ba49fd1776eb9ad9c2bb3ce967f14d2a1c072cf8f7313bd2bbbd75f2e2",
    ),
    "pulse": (
        "b6ba31145",
        977301,
        "86264271ec3e004d605c0ab056bb13502f8b55dc9bdfaafa0164b45734f0d128",
    ),
    "route": ("9c89de834", 977601, None),
}
GROUPS = {
    "ridge": {
        "mistake": [0, 5, 6, 8, 7],
        "pulse": [0, 1, 2, 3, 4],
        "route": [0, 1, 2, 3, 4],
    },
    "bounded": {"boundwrite": [0, 7, 12], "route": [0, 5, 6]},
    "retained": {"pulse": [0, 9], "route": [0, 13]},
}
KEYS = ("hits", "byType", "language", "fixed", "lost")
TIMES = ("seconds", "medianSeconds", "p95Seconds", "perCorrect", "peakMiB", "extraMiB")


def panel(raw, yes, conflict, english, layout):
    s = raw["scores"]
    if (
        s.ndim != 4
        or len(s) < 2
        or s.shape[1:] != (8, 4, 2)
        or s.dtype != np.float32
        or not np.isfinite(s).all()
        or yes.shape != (8, 4, 2)
        or yes.dtype != np.bool_
        or any(m.shape != (8, 4) or m.dtype != np.bool_ for m in (conflict, english))
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
        or not np.array_equal(conflict, yes[..., 0] != yes[..., 1])
        or not np.array_equal(english, layout % 2 == 0)
    ):
        raise ValueError("Inconsistent assignments or scores")
    order = np.argsort(layout.ravel())
    target = yes.reshape(32, 2)[order].reshape(8, 2, 2, 2)
    if not np.array_equal(target[:, :, 0], target[:, :, 1]) or not np.all(
        conflict.ravel()[order].reshape(8, 2, 2).sum(1) == 1
    ):
        raise ValueError(
            "One conflict per situation and matching translations required"
        )
    ns, peak, baseline = (raw[key] for key in ("ns", "peak", "baseline"))
    if (
        any(
            a.shape != (len(s), 8) or a.dtype != np.int64 or (a <= 0).any()
            for a in (ns, peak, baseline)
        )
        or (peak < baseline).any()
    ):
        raise ValueError("Invalid resource trace")
    good = (s > 0) == yes
    ctx = good.reshape(len(s), 32, 2)[:, order].reshape(len(s), 8, 8).sum(-1)
    for i in range(8):
        np.testing.assert_array_equal(ctx[:, i], good[:, layout // 4 == i].sum((1, 2)))
    hits = ctx.sum(1).tolist()

    def split(mask):
        return np.column_stack([good[:, m].sum((1, 2)) for m in (mask, ~mask)]).tolist()

    totals = [sum(map(int, row)) for row in ns]
    return {
        "hits": hits,
        "contexts": ctx.tolist(),
        "byType": split(conflict),
        "language": split(english),
        "fixed": (good[-1] & ~good[:-1]).sum((1, 2, 3)).tolist(),
        "lost": (~good[-1] & good[:-1]).sum((1, 2, 3)).tolist(),
        "seconds": [t / 1e9 for t in totals],
        "medianSeconds": (np.median(ns, axis=1) / 1e9).tolist(),
        "p95Seconds": (np.quantile(ns, 0.95, axis=1) / 1e9).tolist(),
        "perCorrect": [
            t / (n * 1e9) if n else None for t, n in zip(totals, hits, strict=True)
        ],
        "peakMiB": (peak.max(1) / 2**20).tolist(),
        "extraMiB": ((peak - baseline).max(1) / 2**20).tolist(),
    }


def combine(panels):
    if not 1 <= len(panels) <= 3:
        raise ValueError("Need one through three panels")
    k = len(panels[0]["hits"])
    for row in panels:
        ctx = np.asarray(row["contexts"])
        if (
            ctx.shape != (k, 8)
            or k < 2
            or ctx.dtype.kind != "i"
            or (ctx < 0).any()
            or (ctx > 8).any()
            or not np.array_equal(ctx.sum(1), row["hits"])
        ):
            raise ValueError("Inconsistent contexts")
        for key in ("byType", "language"):
            a = np.asarray(row[key])
            if a.shape != (k, 2) or not np.array_equal(a.sum(1), row["hits"]):
                raise ValueError("Unexpected partition totals")
    totals = {key: np.sum([a[key] for a in panels], axis=0).tolist() for key in KEYS}
    ctx = np.concatenate([np.asarray(a["contexts"]) for a in panels], axis=1)
    comparisons = [compare(d) for d in ctx[-1] - ctx[:-1]]
    for i, p in enumerate(comparisons):
        if p["net"] != totals["fixed"][i] - totals["lost"][i]:
            raise ValueError("Counts and paired corrections disagree")
    return {**totals, "comparisons": comparisons}


def read(root, stem, route_seal):
    from rtm_repair_memodaydory_core import REV
    from rtm_repair_memodaydory_mistake_prepare import design, targets
    from rtm_repair_memodaydory_route_run import FROZEN, WEIGHTS

    suffix, seed, digest = PANELS[stem]
    folder = root / f"rtm-dory2-cpu-{stem}-{suffix}"
    path = folder / (stem + ".json")
    raw = io.load(path, digest or route_seal)
    info = json.loads(path.read_text())
    if (
        info["checkpoint"] != REV
        or not info["registration"].startswith(suffix)
        or info["weights"] != (FROZEN if stem == "boundwrite" else WEIGHTS)
        or (stem == "route" and info["frozen"] != FROZEN)
        or info["questions"] != io.sha(folder / "questions.npz")
        or (info["backend"], info["threads"], info["loops"], info["chunk"])
        != ("cpu", 6, 1, 2)
        or len(info["arms"]) != len(raw["scores"])
    ):
        raise ValueError("Different physical protocol")
    card = json.loads((folder / "scores.json").read_text())
    if not json.loads((folder / "check.json").read_text())["reproduced"]:
        raise ValueError("Missing primary audit")
    return raw, info["arms"], card, (*targets(seed), design(seed)[1])


def report(root, route_seal, factor_seal):
    from rtm_repair_memodaydory_factor import run
    from rtm_repair_memodaydory_route_run import FROZEN, WEIGHTS

    rr = root / "rtm-dory2-cpu-route-9c89de834"
    fr = root / "rtm-dory2-factor-3f192bbaf"
    saved = json.loads((fr / "check.json").read_text())
    if (
        not saved.get("verified")
        or saved.get("seal") != factor_seal
        or saved.get("route") != route_seal
    ):
        raise ValueError("Independent contrast audit required before combining panels")
    if run("verify", rr, route_seal, fr, factor_seal) != saved:
        raise ValueError("Contrast replay mismatch")
    if (
        io.sha(root / "rtm-dory2-cpu-mistake-db514a2a1" / "weights.npz") != WEIGHTS
        or io.sha(root / "rtm-dory2-cpu-boundwrite-f154c418f" / "frozen.npz") != FROZEN
    ):
        raise ValueError("Changed control coefficients")
    data = {stem: read(root, stem, route_seal) for stem in PANELS}
    records = {}
    for name, indices in GROUPS.items():
        expected = None
        parts = {}
        for stem, ids in indices.items():
            raw, names, card, masks = data[stem]
            arms = [names[i] for i in ids]
            if expected and arms != expected:
                raise ValueError("Nonmatching fixed paths")
            expected = arms
            p = panel(
                {k: raw[k][ids] for k in ("scores", "ns", "peak", "baseline")}, *masks
            )
            for key in ("hits", "language", "byType", *TIMES):
                if p[key] != [card[key][j] for j in ids]:
                    raise ValueError(f"Disagreement with {stem} scorecard at {key}")
            parts[stem] = p
        records[name] = {
            "paths": indices,
            "arms": expected,
            "panels": parts,
            **combine(list(parts.values())),
        }
    return {
        "registration": REG,
        "route": route_seal,
        "factor": factor_seal,
        "source": {k: a[2] or route_seal for k, a in PANELS.items()},
        "groups": records,
        "verified": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("route_seal")
    parser.add_argument("factor_seal")
    a = parser.parse_args()
    print(
        json.dumps(
            report(io.ROOT, a.route_seal, a.factor_seal),
            sort_keys=True,
            allow_nan=False,
        )
    )
