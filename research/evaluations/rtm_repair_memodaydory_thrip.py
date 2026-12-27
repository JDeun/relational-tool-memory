"""THRIP. Correct the omitted common likelihood before comparing raw memories."""

import json

import rtm_repair_memodaydory_dragonfly as a
import torch

TOL = 1e-8
HORIZONS = (16, 32, 48, 64, 96, 112)


def scale(b, ref):
    mu = ref[:, :-1, :, 1].sum(-1)
    factor = a.DECAY * (1 + b * mu) / (1 + b.abs())
    if not (factor > 0).all():
        raise ArithmeticError("invalid mass")
    return torch.cat((torch.ones_like(b[:, :1]), factor.cumprod(1)), 1)


def report(x, ref, expected, steps):
    x = x[:, : steps + 1]
    true = ref[:, : steps + 1]
    den = x[..., 0].sum(-1)
    valid = (den > 0) & x.isfinite().all((-2, -1))
    norm = x / torch.where(valid, den, 1.0)[..., None, None]
    delta = (norm - true).abs().amax((-1, -2))
    bad = (~valid) | (delta > TOL)
    group = (norm[..., 1].sum(-1) - true[..., 1].sum(-1)).abs()
    extreme = bad.nonzero()
    return {
        "first_error": int(extreme[:, 1].min()) if bad.any() else None,
        "invalid": int((~valid).sum()),
        "above_or_invalid": int(bad.sum()),
        "raw_error": float((x - expected[:, : steps + 1]).abs().max()),
        "max_normalized_valid": float(delta[valid].max()),
        "max_group_valid": float(group[valid].max()),
        "minimum_mass": float(den.min()),
        "negative_weights": int(((norm[..., 0] < -TOL) & valid[..., None]).sum()),
    }


def audit():
    b = a.evidence(1897101, 16, max(HORIZONS), 9 / 16)
    ref = a.reference(b)
    params = a.parameters(b)
    z = scale(b, ref)
    expected = ref * z[..., None, None]
    return {
        name: {n: report(rows, ref, expected, n) for n in HORIZONS}
        for name, rows in (
            ("sequential", a.read(a.d.recurrent, params)),
            ("parallel", a.read(a.d.parallel, params)),
        )
    }


if __name__ == "__main__":
    a.setup()
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
