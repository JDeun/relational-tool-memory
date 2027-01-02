"""R1826. Assess residual writes, retaining the previous reader as a control."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_assess as assess
import rtm_trust_analog_residual as variant
import torch

exp, grade = assess.exp, assess.grade
PRIOR = "1982c884f29b78d51c31056c2af2cb27b4b627e876a469c8ba14e7409a132913"
SOURCE = "4641b1356f3eeb8133a0a028cc2e5cc17d9314b473e6ea13950d160a1601ce17"
REPORT = grade.report


def impact(p, e):
    a, b = np.abs(p[0] - p[exp.NAMES.index("damaged")])
    return ((1 - e) * a + e * b).mean(-1)


def augment(run, lock, names, make, omit):
    assert run == 1823 and names == assess.NAMES
    path = exp.mem.data.root / "rtm-autoresearch-1823-writes.json"
    assert grade.prior.seal.sha(path) == SOURCE
    ref = json.loads(path.read_text())["panels"]
    counts = grade.source.grade.score.draws()
    changed = {}

    def predictions(key):
        p = make(key)
        np.testing.assert_allclose(
            p[:, names.index("masked")], p[:, names.index("weight")], rtol=0, atol=1e-10
        )
        return np.concatenate([p, baseline[key][:, :1]], axis=1)

    with np.load(
        exp.mem.data.root / "rtm-autoresearch-1822-writes.npz", allow_pickle=False
    ) as baseline:
        result = REPORT(1826, lock, (*names, "previous"), predictions, omit)
        with np.load(variant.PATH, allow_pickle=False) as current:
            for key, _, _, _, valid, _ in grade.prior.pools():
                for phase, start in (("usual", 0), ("shifted", 128)):
                    name = key + "_" + phase
                    active = np.arange(len(valid)) // 128 == start // 128
                    changed[name] = {}
                    for e, x, y in zip(
                        grade.RATES, current[key], baseline[key], strict=True
                    ):
                        delta, prev = impact(x, e), impact(y, e)
                        rows = {}
                        for tag, m in (("matched", valid), ("mismatch", ~valid)):
                            sel = active & m
                            assert sel.sum() == 64
                            row = result["panels"][name][str(e)][tag]
                            assert (
                                abs(
                                    row["previous"]["brier"]
                                    - ref[name][str(e)][tag]["internal"]["brier"]
                                )
                                < 1e-12
                            )
                            change = grade.source.grade.compare(
                                (delta - prev)[sel], counts
                            )
                            rows[tag] = {
                                "current": float(delta[sel].mean()),
                                "previous": float(prev[sel].mean()),
                                "increase": change["gain"],
                                "bounds": change["bounds"],
                            }
                        changed[name][str(e)] = rows
    return result | {"impact": changed, "baseline": PRIOR, "priorReport": SOURCE}


def evaluate(lock):
    assert grade.prior.seal.sha(exp.PATH) == PRIOR
    with (
        patch.object(exp, "assemble", variant.assemble),
        patch.object(exp, "PATH", variant.PATH),
        patch.object(grade, "report", augment),
    ):
        return assess.evaluate(lock)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
