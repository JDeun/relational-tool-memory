"""Secondary paired-score intervention. Never change the 12 primary measurements."""

import argparse
import json
from math import log
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "b14204f66381378e6e3462b240cb0ad7157b17d4"
MODES = ["original", "threshold", "contrast", "thresholdMean", "reverse"]
THRESHOLD = log(3)


def project(scores):
    if (
        scores.shape != (12, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need complete paired FP32 model scores")
    x = scores.astype(np.float64)
    across = x[..., ::-1]
    mid = (x + across) * 0.5
    d = (x - across) * 0.5
    use = np.abs(x - across) >= THRESHOLD
    return np.stack(
        (x, np.where(use, d, x), d, np.where(use, d, mid), np.where(use, -d, x))
    )


def grade(scores, derived, yes, conflict, english):
    from rtm_repair_memodaydory_pairbiascheck import verify

    secondary = verify(scores, derived, yes, conflict, english)
    good = (derived > 0) == yes

    def hits(a):
        return a.sum(axis=(2, 3, 4)).tolist()

    def pairs(mask):
        return (good.all(-1) & mask).sum(axis=(2, 3)).tolist()

    report = {
        "hits": hits(good),
        "conflictHits": hits(good & conflict[..., None]),
        "invariantHits": hits(good & ~conflict[..., None]),
        "englishHits": hits(good & english[..., None]),
        "koreanHits": hits(good & ~english[..., None]),
        "corrected": hits(good & ~good[:1]),
        "harmed": hits(~good & good[:1]),
        "bothConflict": pairs(conflict),
        "bothInvariant": pairs(~conflict),
    }
    if report != secondary:
        raise ValueError("Scalar paired replay mismatch")
    c = 9
    acc, full, invariant = map(report.get, ("hits", "bothConflict", "invariantHits"))
    criteria = {
        "gainTwo": acc[1][c] >= acc[0][c] + 2,
        "moreBothConflict": full[1][c] > full[0][c],
        "noInvariantDrop": invariant[1][c] >= invariant[0][c],
        "beatsReverse": acc[1][c] > acc[4][c],
    }
    mask = np.abs(derived[0, ..., 0] - derived[0, ..., 1]) >= THRESHOLD
    # Same threshold for all arms. Distinguish activation from a sign change.
    return {
        **report,
        "criteria": criteria,
        "secondaryPass": all(criteria.values()),
        "aboveAdjustedControls": acc[1][c] > max(acc[1][:4]),
        "activatedByType": np.stack(
            [(mask & flag).sum((1, 2)) for flag in (conflict, ~conflict)], 1
        ).tolist(),
        "changedPairs": ((derived[1] > 0) != (derived[0] > 0))
        .any(-1)
        .sum((1, 2))
        .tolist(),
        "verified": True,
    }


def payload(panel, seal):
    from rtm_repair_memodaydory_pulse_run import expected

    path = panel / "pulse.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in expected().items()):
        raise ValueError("Foreign pulse registration")
    return raw["scores"], {
        "registration": REG,
        "pulse": seal,
        "arms": info["arms"],
        "modes": MODES,
        "threshold": THRESHOLD,
    }


def run(command, panel, seal, folder, digest=None):
    path = folder / "pairbias.json"
    scores, meta = payload(panel, seal)
    if command == "freeze":
        io.save(path, meta, {"derived": project(scores)})
        return
    if command != "verify" or not digest:
        raise ValueError("A separate seal for paired scores is required")
    raw = io.load(path, digest)
    if set(raw) != {"derived"} or json.loads(path.read_text()) != {
        **meta,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected post-processing registration")
    np.testing.assert_array_equal(raw["derived"], project(scores), strict=True)
    for file in ("check.json", "detail.json"):
        if json.loads((panel / file).read_text()).get("seal") != seal:
            raise ValueError("Complete the original measurements and checks first")
    from rtm_repair_memodaydory_pulse_score import TEST, report, targets

    if json.loads(
        json.dumps(report("detail", panel, seal), allow_nan=False)
    ) != json.loads((panel / "detail.json").read_text()):
        raise ValueError("Different pulse detail")
    out = grade(scores, raw["derived"], *targets(TEST))
    scoresheet = json.loads((panel / "scores.json").read_text())
    if out["hits"][0] != scoresheet["hits"]:
        raise ValueError("Original scores were not reproduced")
    return {**meta, "seal": digest, **out}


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
