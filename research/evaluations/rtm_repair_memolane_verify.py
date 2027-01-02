"""R8028. Reconstruct native requests and independently enumerate approved targets."""

import numpy as np
import rtm_repair_memolane_env as env


def _require(array, shape, kinds, field):
    if array.shape != shape or array.dtype.kind not in kinds:
        raise ValueError(f"Unexpected {field} shape or dtype")


def _targets(transport, site, now, preferred, other, request):
    if request <= 0 or preferred == other:
        raise ValueError("Expected a positive request and two distinct lanes")
    approved = {
        lane: {
            amount
            for amount in range(1, request + 1)
            if env.preview(transport, site, now, lane, amount)
        }
        for lane in (preferred, other)
    }
    full = next(
        (lane for lane in (preferred, other) if request in approved[lane]), None
    )
    if full is None:
        raise ValueError("Neither lane can serve the request")
    best = max(approved[preferred])
    shared = max(approved[preferred] & approved[other])
    return ((full, request), (preferred, best)), request in approved[other], shared


def verify(d, y, z):
    """Replay both tasks, evaluating the raw continuation with no normalization."""
    for keys, kinds in (
        (("transport", "site", "preferred", "other"), "U"),
        (("cap", "request"), "iu"),
        (("historical", "fresh", "old", "now"), "b"),
    ):
        for field in keys:
            _require(d[field], (32,), kinds, field)
    _require(y["suffix"], (2, 32, 2, 3), "U", "suffix")
    _require(z["checks"], (2, 32, 2, 3, 3), "b", "checks")
    _require(z["summary"], (2, 2, 3, 3), "f", "summary")
    checks = np.empty_like(z["checks"])
    for i in range(32):
        transport, site, preferred, other, request, old, now = (
            d[name].item(i)
            for name in (
                "transport",
                "site",
                "preferred",
                "other",
                "request",
                "old",
                "now",
            )
        )
        targets, fresh, shared = _targets(
            transport, site, now, preferred, other, request
        )
        if (
            env.preview(transport, site, old, preferred, request) != d["historical"][i]
            or fresh != d["fresh"][i]
            or shared != min(request, d["cap"][i])
        ):
            raise ValueError(
                f"Stored previews or capacity disagree with policy at row {i}"
            )
        start = env.prefix(transport, site)
        forced = env.suffix(transport, preferred, request).removesuffix(
            str(request) + "}}}"
        )
        if not forced.endswith(":"):
            raise ValueError("Expected a fixed prefix through the quantity colon")
        for m, task, arm in np.ndindex(2, 2, 3):
            key = (m, i, task, arm)
            raw = y["suffix"].item(key)
            valid, approved, lane, amount = env.execute(
                transport, site, now, start, forced + raw if task else raw
            )
            checks[key] = (
                valid,
                valid and approved,
                valid and approved and (lane, amount) == targets[task],
            )
    summary = checks.sum(axis=1) / 32
    np.testing.assert_array_equal(checks, z["checks"])
    np.testing.assert_array_equal(summary, z["summary"])
    return {"checks": checks, "summary": summary}


def report(*, save=False):
    import rtm_repair_memolane_data as p

    d = p.io.load(p.DEST, p.PINS[8023])
    y = p.io.load(p.file(8026, "policy"), p.PINS[8026])
    z = p.io.load(p.file(8027, "score"), p.PINS[8027])
    result = verify(d, y, z)
    meta = {
        "run": 8028,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8023, 8026, 8027)],
        "layout": "Enumerate both lanes and all positive amounts up to each request, replay the raw continuations and verify validity, approval and exact success by model, case, task and arm. Summary averages the 32 cases.",
    }
    if save:
        p.io.save(p.file(8028, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
