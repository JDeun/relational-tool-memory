"""Score or independently verify the focused study after the raw capture is sealed."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_focusfit as training
from rtm_repair_memodaydory_focuscheck import check
from rtm_repair_memodaydory_focuspanel import design
from rtm_repair_memodaydory_focusrun import EXPECTED, schedule

DIRECT = (1, 2, 4, 5, 6, 8)


def evaluate(raw):
    np.testing.assert_array_equal(raw["order"], schedule(), strict=True)
    scores = raw["scores"]
    if (
        scores.shape != (9, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid scores")
    for key in ("ns", "peak", "baseline"):
        a = raw[key]
        if a.shape != (9, 8) or a.dtype != np.int64 or (a <= 0).any():
            raise ValueError("Expected positive time and memory")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid peak")
    codes, layout = design()
    number = layout.ravel()
    assignment = codes[number // 4]
    conflict = number // 2 % 2 == assignment // 4
    yes = np.where(
        conflict[:, None],
        np.arange(2) == assignment[:, None] % 2,
        (assignment[:, None] // 2) % 2 == 1,
    )
    good = (scores.reshape(9, 32, 2) > 0) == yes
    original = good[[0, 1, 2, 3, 4, 1, 2, 3, 4]]

    def parts(mask, values=good):
        return np.stack([values[:, m].sum((1, 2)) for m in (mask, ~mask)], axis=1)

    hits = good.sum((1, 2)).tolist()
    by = parts(conflict)
    ns = raw["ns"]
    totals = [sum(int(t) for t in row) for row in ns]
    best = min(DIRECT, key=lambda i: (-hits[i], totals[i], i))
    peaks = raw["peak"].max(1).tolist()
    improved = hits[7] >= hits[3] + 2 and bool((by[7] >= by[3]).all())
    more = hits[7] > max(hits[0], hits[best])
    cost = (
        hits[best] > 0
        and hits[7] > 0
        and 20 * totals[7] * hits[best] <= 21 * totals[best] * hits[7]
        and 20 * peaks[7] <= 21 * peaks[best]
    )
    return {
        "hits": hits,
        "byType": by.tolist(),
        "language": parts(number % 2 == 0).tolist(),
        "corrected": parts(conflict, good & ~original).tolist(),
        "harmed": parts(conflict, original & ~good).tolist(),
        "seconds": [v / 1e9 for v in totals],
        "medianSeconds": (np.median(ns, axis=1) / 1e9).tolist(),
        "minSeconds": (ns.min(1) / 1e9).tolist(),
        "maxSeconds": (ns.max(1) / 1e9).tolist(),
        "perCorrect": [
            t / (h * 1e9) if h else None for t, h in zip(totals, hits, strict=True)
        ],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": ((raw["peak"] - raw["baseline"]).max(1) / 2**20).tolist(),
        "bestDirect": best,
        "improved": improved,
        "cost": cost,
        "moreCorrect": more,
        "superior": improved and more and cost,
    }


def validate_fit(f):
    np.testing.assert_array_equal(f["indices"], training.picks(), strict=True)
    with np.load(training.m.file(9749, "data").with_suffix(".npz")) as r:
        np.testing.assert_array_equal(f["y"], r["y"][training.picks()], strict=True)
    for name in ("ns", "peak", "baseline"):
        if f[name].shape != (4,) or f[name].dtype != np.int64 or (f[name] <= 0).any():
            raise ValueError("Invalid training capture")
    if (f["peak"] < f["baseline"]).any():
        raise ValueError("Invalid training peak")
    for key, width in (
        ("x", 6145),
        ("z", 6145),
        ("pre", 3072),
        ("late", 3072),
        ("base", None),
    ):
        if (
            f[key].shape != ((1, 16, width) if width else (1, 16))
            or f[key].dtype != np.float32
        ):
            raise ValueError("Invalid training row")
    if not all(np.isfinite(v).all() for v in f.values()):
        raise ValueError("Invalid training values")
    ref = training._fit(f, f["y"])
    for name, value in ref.items():
        if name not in ("rtmW", "rtmV"):
            np.testing.assert_allclose(f[name], value, rtol=1e-5, atol=1e-6)
    # Eigenvectors may flip or rotate across CPU libraries. Compare maps
    # in the reference basis and independently test the basis itself.
    v = f["rtmV"][0].astype(np.float64)
    q = ref["rtmV"][0].astype(np.float64)
    rotation = v @ q.T
    np.testing.assert_allclose(v @ v.T, np.eye(4), rtol=0, atol=1e-5)
    np.testing.assert_allclose(rotation @ q, v, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        f["rtmW"][0] @ rotation, ref["rtmW"][0], rtol=1e-5, atol=1e-6
    )


def report(folder, digest, verify):
    path = folder / "panel.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    fit = folder / "focusfit.npz"
    if any(info.get(k) != v for k, v in EXPECTED.items()) or info["focusfit"] != io.sha(
        fit
    ):
        raise ValueError("Changed provenance")
    if verify:
        with np.load(fit) as f:
            validate_fit(dict(f))
        return check(raw, json.loads((folder / "scores.json").read_text()))
    return evaluate(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    a = parser.parse_args()
    print(
        json.dumps(
            report(a.folder, a.digest, a.command == "verify"),
            sort_keys=True,
            allow_nan=False,
        )
    )
