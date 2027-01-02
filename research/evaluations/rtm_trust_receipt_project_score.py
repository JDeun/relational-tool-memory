"""R1818. Separate the projection step from representation change and refitting."""

import json
import sys

import numpy as np
import rtm_trust_receipt_preserve_score as prior
import rtm_trust_receipt_project as study
import torch

source = prior.score.source
REF = "f8d1831386ecaf3b4c52dd24412324d63cbc18844a836a43a7163fa28027d54f"


def decompose(losses, mask, counts):
    original, projected, refit = losses[:, mask]
    first = source.grade.compare(original - projected, counts)
    second = source.grade.compare(projected - refit, counts)
    full = source.grade.compare(original - refit, counts)
    assert abs(first["gain"] + second["gain"] - full["gain"]) < 1e-12
    return {
        "original": float(original.mean()),
        "projected": float(projected.mean()),
        "refit": float(refit.mean()),
        "projectionGain": first,
        "remainingGain": second,
        "totalGain": full,
    }


def analyze(before, mid, after, y, matched, e, reference, counts):
    assert matched.shape == (128,) and (matched.reshape(4, 2, 16).sum(2) == 8).all()
    rows = {}
    for k, a, b, c in zip(study.NAMES, before, mid, after, strict=True):
        costs = np.stack([source.loss(p, y, e) for p in (a, b, c)])
        result = {}
        for name, mask, field in (
            ("matched", matched, "brier"),
            ("mismatch", ~matched, "mismatchBrier"),
        ):
            part = decompose(costs, mask, counts)
            assert abs(part["original"] - reference["prior_" + k][field]) < 1e-12
            assert abs(part["refit"] - reference[k][field]) < 1e-12
            result[name] = part
        rows[k] = result
    return rows


def report(lock):
    path = study.data.root / "rtm-autoresearch-1815-preserve.json"
    assert study.data.seal.sha(path) == REF and study.data.seal.sha(study.PATH) == lock
    reference = json.loads(path.read_text())["panels"]
    counts = source.grade.score.draws()
    panels = {}
    with (
        np.load(study.PATH, allow_pickle=False) as f,
        np.load(study.study.PATH, allow_pickle=False) as h,
    ):
        for k, v in study.prepare().items():
            np.testing.assert_array_equal(f[k], v)
        for key, prev, _, y, matched, _ in prior.pools():
            assert prior.score.NAMES[-len(study.NAMES) :] == study.NAMES
            old = prev[:, -len(study.NAMES) :]
            mid = f[key]
            after = h[key]
            for phase, start in (("usual", 0), ("shifted", 128)):
                name = key + "_" + phase
                sl = slice(start, start + 128)
                panels[name] = {
                    str(e): analyze(
                        a[:, :, sl],
                        b[:, :, sl],
                        c[:, :, sl],
                        y[sl],
                        matched[sl],
                        e,
                        reference[name][str(e)]["rows"],
                        counts,
                    )
                    for e, a, b, c in zip(study.RATES, old, mid, after, strict=True)
                }
    return {
        "run": 1818,
        "source": lock,
        "reference": REF,
        "exploratory": True,
        "newTargets": 0,
        "panels": panels,
        "positiveAtTen": {
            k: sum(
                r["0.1"]["internal"]["matched"][k]["gain"] > 0 for r in panels.values()
            )
            for k in ("projectionGain", "remainingGain", "totalGain")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, sort_keys=True, indent=2))
