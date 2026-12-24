"""Separate the influence of the displayed instruction and the routed report."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "3f192bbaff45c117387d751d5133c7b368812347"
PATHS = [0, 1, 2, 3, 5, 8, 10, 11, 12]
NAMES = ["T", "B", *(f"d{i}" for i in PATHS)]
COMPARE = [NAMES.index("d" + str(i)) for i in (0, 8, 1, 2, 3, 5, 12)]


def project(scores):
    if (
        scores.shape != (14, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected fourteen paired, finite FP32 paths")
    x = scores.astype(np.float64)
    d = x[..., 0] - x[..., 1]
    report = (d[8] - d[11]) * 0.5
    instruction = (d[8] + d[11]) * 0.5
    return np.stack([report, instruction, *d[PATHS]])


def _win(left, right):
    return (left > right).astype(float) + 0.5 * (left == right)


def grade(scores, contrasts, yes, conflict, english, layout):
    from rtm_repair_memodaydory_factorcheck import check

    np.testing.assert_array_equal(project(scores), contrasts, strict=True)
    audit = check(scores, contrasts, yes, conflict, english, layout)
    strength = abs(contrasts)

    def auc(mask):
        x = strength[:, mask & conflict, None]
        y = strength[:, mask & ~conflict][:, None, :]
        return _win(x, y).mean((1, 2)).tolist()

    # Average the paired ranks over 8 situations x 2 languages.
    # After ordering, the middle axis of each situation contains the questions.
    indices = np.argsort(layout.ravel()).reshape(8, 2, 2).transpose(0, 2, 1)
    pairs = strength.reshape(len(contrasts), -1)[:, indices]
    order = conflict.ravel()[indices]
    x, y = (pairs[:, mask] for mask in (order, ~order))
    matched = _win(x, y).mean(1)
    positive = yes[conflict, 0]
    oriented = contrasts[:, conflict] * np.where(positive, 1.0, -1.0)
    all_auc = auc(np.ones_like(conflict))
    en, ko = auc(english), auc(~english)
    beats = all_auc[0] > max(all_auc[i] for i in COMPARE)
    keeps = all(a[0] >= max(a[i] for i in COMPARE[:2]) for a in (en, ko))
    result = {
        "auc": all_auc,
        "english": en,
        "korean": ko,
        "paired": matched.tolist(),
        "orientation": (oriented > 0).sum(1).tolist(),
        "zeros": (oriented == 0).sum(1).tolist(),
        "promising": bool(beats and keeps),
    }
    if audit != result:
        raise ValueError("Scalar replay of the ranked contrasts disagrees")
    return result


def payload(panel, seal):
    from rtm_repair_memodaydory_route_run import expected

    path = panel / "route.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in expected().items()):
        raise ValueError("Foreign route registration")
    return raw, {"registration": REG, "route": seal, "names": NAMES}


def resources(raw):
    paths = [[8, 11], [8, 11], *([j] for j in PATHS)]
    ns, peak, baseline = (raw[k] for k in ("ns", "peak", "baseline"))
    for a in (ns, peak, baseline):
        if a.shape != (14, 8) or a.dtype != np.int64 or (a <= 0).any():
            raise ValueError("Invalid route resources")
    if (peak < baseline).any():
        raise ValueError("Invalid high water mark")
    return {
        "paths": paths,
        "sumSeconds": [sum(map(int, ns[p].flat)) / 1e9 for p in paths],
        "peakMiB": [int(peak[p].max()) / 2**20 for p in paths],
        "extraMiB": [int((peak[p] - baseline[p]).max()) / 2**20 for p in paths],
    }


def run(command, panel, seal, folder, digest=None):
    path = folder / "factor.json"
    raw, meta = payload(panel, seal)
    scores = raw["scores"]
    if command == "freeze":
        if digest is not None or any(
            (panel / f).exists() for f in ("scores.json", "check.json", "detail.json")
        ):
            raise ValueError("Contrasts must be sealed before grading")
        io.save(path, meta, {"contrasts": project(scores)})
        return
    if command != "verify" or not digest:
        raise ValueError("Require an independent digest for derived contrasts")
    sealed = io.load(path, digest)
    if set(sealed) != {"contrasts"} or json.loads(path.read_text()) != {
        **meta,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Foreign contrasts")
    contrasts = sealed["contrasts"]
    np.testing.assert_array_equal(contrasts, project(scores), strict=True)
    for name in ("check", "detail"):
        if json.loads((panel / (name + ".json")).read_text()).get("seal") != seal:
            raise ValueError("Verify the physical run first")
    from rtm_repair_memodaydory_mistake_prepare import design, targets
    from rtm_repair_memodaydory_route_prepare import TEST
    from rtm_repair_memodaydory_route_score import report

    detail = json.loads((panel / "detail.json").read_text())
    if json.loads(json.dumps(report("detail", panel, seal), allow_nan=False)) != detail:
        raise ValueError("Mismatch in original physical checks")
    graded = grade(scores, contrasts, *targets(TEST), design(TEST)[1])
    return {
        **meta,
        "seal": digest,
        **graded,
        "sequential": resources(raw),
        "verified": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("panel", type=Path)
    p.add_argument("seal")
    p.add_argument("folder", type=Path)
    p.add_argument("digest", nargs="?")
    a = p.parse_args()
    out = run(a.command, a.panel, a.seal, a.folder, a.digest)
    if out is not None:
        print(json.dumps(out, sort_keys=True, allow_nan=False))
