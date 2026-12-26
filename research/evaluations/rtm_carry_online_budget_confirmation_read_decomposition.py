"""R5573. Matched gain identities and leave-one-group sensitivity, without refitting."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_score as s

source = s.source
REG = "d1dbb5457029e18b78f556b80eeb494c25ed0ea4"
LOCK = "5b31f0490d26b48b711bff650ca6fe5db6d833b9c8f116992afd480312b7a85f"
DEST = source.ROOT / "rtm-autoresearch-5573-confirmation-read-decomposition.json"
TERMS = (
    "total",
    "raw",
    "coefficient",
    "activation",
    "vsDisabled",
    "vsRaw",
    "vsWrite",
    "vsPreMLP",
    "vsCoefficients",
)


def decompose(a, b):
    if a.shape != b.shape or a.shape[-1] != 12 or not np.isfinite([a, b]).all():
        raise ValueError("Two aligned panels required")
    np.testing.assert_allclose(a[..., -3:], b[..., -3:], rtol=0, atol=1e-12)
    h, z, r = (a[..., j] for j in (0, 7, 5))
    x, y, t = (b[..., j] for j in (0, 7, 5))
    terms = np.stack(
        [
            x - h,
            t - r,
            (y - t) - (z - r),
            (x - y) - (h - z),
            x - y,
            x - t,
            *(x - b[..., j] for j in (3, 1, 2)),
        ],
        axis=-1,
    )
    err = float(abs(terms[..., 0] - terms[..., 1:4].sum(-1)).max())
    assert err < 1e-12
    return terms, err


def exclusions(cells):
    if cells.shape != (4, 4, len(TERMS)):
        raise ValueError("Panel and family required")

    def omit(x):
        return (x.sum(0) - x) / (len(x) - 1)

    return {
        "cell": omit(cells.reshape(16, -1)),
        "panel": omit(cells.mean(1)),
        "family": omit(cells.mean(0)),
    }


def analyze(left, right):
    blocks, a = decompose(np.array(left["blocks"]), np.array(right["blocks"]))
    guards, b = decompose(np.array(left["guards"]), np.array(right["guards"]))
    cells = blocks.mean((1, 2, 3))
    summary = cells.mean((0, 1))
    np.testing.assert_allclose(
        summary, guards[..., 0, :].mean((0, 1, 2)), atol=1e-12, rtol=0
    )
    omitted = exclusions(cells)
    return {
        "cells": cells.tolist(),
        "guards": guards.tolist(),
        "means": summary.tolist(),
        "errors": [a, b],
        "excluding": {k: v.tolist() for k, v in omitted.items()},
        "survivesFamily": bool((omitted["family"][:, 4] > 0).all()),
        "pass": bool(all((x[:, 4:] > 0).all() for x in omitted.values())),
    }


def report():
    assert source.sha(s.DEST) == LOCK
    b = json.loads(s.DEST.read_text())
    path = s.hzn.path(5555)
    assert source.sha(path) == b["baseline"] == s.prior.s.proj.FULL
    a = json.loads(path.read_text())
    assert (
        a["axes"]["blocks"]
        == b["axes"]["blocks"]
        == "panel environment schedule error family name"
    )
    assert a["names"] == b["names"] == list(s.m.NAMES) and a["windows"] == b["windows"]
    assert b["registration"] == s.REG and a["registration"] == s.hzn.REG
    cases = {k: analyze(a[k], b[k]) for k in ("R5264", "R5473")}
    return {
        "run": 5573,
        "registration": REG,
        "source": LOCK,
        "baseline": b["baseline"],
        "terms": TERMS,
        "windows": b["windows"],
        "axes": {
            "cells": "panel family term",
            "guards": "environment schedule error window term",
            "cell": "panel-major family-minor",
        },
        "prediction": not all(x["survivesFamily"] for x in cases.values()),
        "pass": all(x["pass"] for x in cases.values()),
        **cases,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    x = report()
    s.m.r.pool.prev.cache.write(DEST, x)
    print(x["pass"])
