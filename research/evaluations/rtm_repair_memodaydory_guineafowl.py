"""GUINEAFOWL. Failures of an intervention when error mechanisms change."""

import json
from collections import defaultdict
from fractions import Fraction as F

import rtm_repair_memodaydory_shearbill as s


def assess(raw, probe):
    a, b, m, d, h = s.moments(raw, probe)
    mass, mean = s.collapse(raw)
    control = defaultdict(F)
    denom = defaultdict(F)
    for (g, _, (x, y, z)), w in raw.items():
        denom[x * y, x * z] += w
        control[x * y, x * z] += g * x * w
    err = bad = F(0)
    for (x, y, z), t in mean.items():
        direct = x * control[x * y, x * z] / denom[x * y, x * z]
        assert t == direct
        estimate = s.compressed((x, y, z), a, b, m)
        err += mass[x, y, z] * abs(estimate - t)
        bad += mass[x, y, z] * (abs(estimate) > 1)
    return {
        "a": str(a),
        "b": str(b),
        "m": str(m),
        "d": str(d),
        "h": str(h),
        "m_gap": str(m - d - h),
        "error_gap": str(h - (1 - d) * a * a),
        "b_gap": str(sum(w * g * r[0] for (g, _, r), w in probe.items()) - a * b),
        "mae": str(err),
        "invalid": str(bad),
        "truth": [str(mean[k]) for k in s.OBS],
    }


def build(d=F(1, 2), **kw):
    return tuple(s.law(F(1, 2), F(-1, 2), d, probe, **kw) for probe in (False, True))


def study():
    modes = {
        "base": {},
        "common": {"common": F(1, 4)},
        "aware": {"aware": True},
        "early": {"early": True},
        "shared": {"shared": F(1, 2)},
    }
    results = {k: assess(*build(**kw)) for k, kw in modes.items()}
    copy = build(aware=True)
    same = build(d=F(0), shared=F(1, 2))
    assert copy == same
    return {"test": results, "indistinguishable": True}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
