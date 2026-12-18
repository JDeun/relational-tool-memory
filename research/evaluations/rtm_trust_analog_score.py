"""R1821. Paired scoring for retrieved outcome memories."""

import json
import sys

import numpy as np
import rtm_trust_analog_memory as mem
import rtm_trust_receipt_preserve_score as prior
import torch

source = prior.score.source
RATES = mem.proj.RATES


def panel(names, p, y, valid, e, counts, omit):
    assert valid.shape == (128,) and (valid.reshape(4, 2, 16).sum(2) == 8).all()
    assert len(set(names)) == len(names)
    loss = {k: source.loss(v, y, e) for k, v in zip(names, p, strict=True)}
    result = {}
    for label, mask in (("matched", valid), ("mismatch", ~valid)):
        result[label] = {
            k: source.grade.compare((v - loss[names[0]])[mask], counts)
            | {"brier": float(v[mask].mean())}
            for k, v in loss.items()
        }
    result["passesSubset"] = (
        all(
            v["better"]
            for k, v in result["matched"].items()
            if k != names[0] and k not in omit
        )
        and result["mismatch"]["weight"]["gain"] >= 0
    )
    return result


def report(run, lock, names, make, omit):
    counts = source.grade.score.draws()
    panels = {}
    for key, prev, _, y, valid, _ in prior.pools():
        p = make(key)
        for k in ("use", "omit", "weight"):
            np.testing.assert_allclose(
                p[:, names.index(k)],
                prev[:, prior.score.NAMES.index("base_" + k)],
                atol=1e-10,
                rtol=0,
            )
        for phase, start in (("usual", 0), ("shifted", 128)):
            sl = slice(start, start + 128)
            panels[key + "_" + phase] = {
                str(e): panel(names, v[:, :, sl], y[sl], valid[sl], e, counts, omit)
                for e, v in zip(RATES, p, strict=True)
            }
    return {
        "run": run,
        "lock": lock,
        "development": True,
        "newTargets": 0,
        "panels": panels,
        "positiveAtTen": {
            k: sum(v["0.1"]["matched"][k]["gain"] > 0 for v in panels.values())
            for k in names[1:]
        },
        "passesSubset": all(
            v["passesSubset"] for p in panels.values() for v in p.values()
        ),
    }


def evaluate(lock):
    assert prior.seal.sha(mem.PATH) == lock
    with np.load(mem.PATH, allow_pickle=False) as f:
        for k, v in mem.prepare().items():
            np.testing.assert_array_equal(f[k], v)
        return report(1821, lock, mem.NAMES, f.__getitem__, {"flipped"})


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
