"""R1763–64. Exact attenuation ceilings for frozen reads on R1762."""

import json

import numpy as np
import rtm_trust_cause_sensitivity_score as audit
import torch

fit, reader = audit.fit, audit.reader
LOCK = "9e9e453211785d533b70fe1accab8b31007cac02e75b32ccd6af3b5e00d22261"
REF = "8ca523c8e91773ae6644e2de963d90ba0a558d10db13342352ba3a6256ff9422"


def optimum(a, b):
    # Mean change in loss at strength w is a*w**2 + b*w.
    w = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a > 0).clip(0, 1)
    return w, -w * (b + w * a)


def reduce(a, b, n):
    u, v = (x.reshape(n, -1).mean(1) for x in (a, b))
    w, improvement = optimum(u, v)
    return w, float(improvement.mean())


def ceilings(source, target, truth, mass):
    delta = target - source
    raw = source - truth
    a = (delta**2) @ mass
    b = (2 * delta * raw) @ mass
    w, allgain = reduce(a, b, 1)
    family, familygain = reduce(a, b, 4)
    gain = {
        "all": allgain,
        "family": familygain,
        "history": reduce(a, b, len(a))[1],
        "request": reduce(a, b, a.size)[1],
        "path": float((np.maximum(0, raw**2 - (target - truth) ** 2) @ mass).mean()),
    }
    assert all(x >= -1e-12 for x in np.diff(list(gain.values())))
    assert gain["all"] >= max(0, -a.mean() - b.mean()) - 1e-12
    return {
        "gain": gain,
        "globalWeight": float(w[0]),
        "familyWeights": family.tolist(),
        "linear": float(-b.mean()),
        "penalty": float(a.mean()),
        "fullGain": float(-b.mean() - a.mean()),
    }


def report():
    ref = reader.root / "rtm-autoresearch-1762-sensitivity.json"
    assert reader.sha(ref) == REF
    prior = json.loads(ref.read_bytes())
    assert prior["source"] == LOCK
    p, mask, _ = audit.load(LOCK)
    data, y, valid, _ = fit.data.limit.prev.repair.load()
    weights = fit.coefficients(data[1], data[2], mask)
    panels = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        idx = np.flatnonzero(valid[start : start + 128]) + start
        y0 = y[idx, :, None]
        mass = fit.early.MASS
        ref = prior["panels"][name]["brier"]

        def read(k, idx=idx, y0=y0, ref=ref, mass=mass):
            u, v = p[fit.ARMS.index(k)][:, idx]
            z = u[..., None] + weights[idx] * (v - u)[..., None]
            assert abs(((z - y0) ** 2 @ mass).mean() - ref[k]) < 1e-12
            return z

        target = read("internal")
        out = {}
        for k, controls in (
            ("no_episode", ("direct", "no_episode")),
            ("same_mixed", ("same_mixed", "mixed", "direct")),
        ):
            result = ceilings(read(k), target, y0, mass)
            assert abs(result["fullGain"] - ref[k] + ref["internal"]) < 1e-12
            result["vs"] = {
                c: {
                    key: value + ref[c] - ref[k]
                    for key, value in result["gain"].items()
                }
                for c in controls
            }
            out[k] = result
        panels[name] = out
    return {
        "runs": [1763, 1764],
        "newTargets": 0,
        "knownTargets": True,
        "reference": REF,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
