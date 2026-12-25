"""Post-seal checks for an exhaustive 8-row cut before recurrent entry."""

import numpy as np

TOL = {"float32": 2e-5, "float64": 1e-12}


def _validate(z, name):
    if name not in TOL:
        raise ValueError("Expected float32 or float64")
    fields = {
        "h": (name, (8, 8)),
        "g": (name, (8, 8)),
        "amp": ("float64", (8,)),
        "tail": ("float64", (8,)),
        "calls": ("int64", (52,)),
        "keep": ("bool", (8,)),
        "prefix": ("int64", ()),
        "suffix": ("int64", ()),
        "peak": ("int64", ()),
    }
    if set(z) != set(fields):
        raise ValueError("Unexpected fields")
    for field, (dtype, tail) in fields.items():
        x = z[field]
        if (
            not isinstance(x, np.ndarray)
            or x.dtype != np.dtype(dtype)
            or x.shape != (2, 256, *tail)
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid {field}")
    if (
        (z["prefix"] <= 0).any()
        or (z["suffix"] < 0).any()
        or not np.array_equal(z["peak"], np.maximum(z["prefix"], z["suffix"]))
    ):
        raise ValueError("Inconsistent storage totals")


def _constant(x):
    # Preserve the distinction between signed zeros when checking the readout.
    return x.tobytes() == np.broadcast_to(x[:, :1], x.shape).tobytes()


def _gains(difference):
    """Positive means the direct execution needed more live bytes."""
    best = int(difference.max())
    return {
        "pairs": int(difference.size),
        "signedLower": int(np.count_nonzero(difference > 0)),
        "equal": int(np.count_nonzero(difference == 0)),
        "signedHigher": int(np.count_nonzero(difference < 0)),
        "maximumSavingsBytes": max(0, best),
        "maxDirectMinusSignedBytes": best,
        "minDirectMinusSignedBytes": int(difference.min()),
    }


def _range(x):
    return [int(x.min()), int(x.max())]


def _bounds(direct, signed, counts):
    out = []
    for n in range(9):
        group = counts == n
        # Each direct mask is compared to ALL signed masks, irrespective of
        # which predictions either policy could actually exit on.
        out.append(
            {
                "kept": n,
                "masks": int(group.sum()),
                "directPeakRange": _range(direct[group]),
                "signedPeakRange": _range(signed[group]),
                "allSigned": _gains(direct[group, None] - signed[None, :]),
                "sameMask": _gains(direct[group] - signed[group]),
            }
        )
    return out


def summarize(z, name):
    """Score both paths in direct, signed order with little-endian mask IDs."""
    _validate(z, name)
    masks = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    counts = masks.sum(axis=1)
    keep = np.broadcast_to(masks, (2, 256, 8))
    calls = z["calls"]
    paths = ("direct", "signed")
    changed = np.flatnonzero((z["g"][0, 0] != z["g"][1, 0]).any(axis=1))
    active = np.flatnonzero(z["amp"][1, 0] != 0)
    full = z["tail"][:, -1:, :]
    with np.errstate(over="ignore"):
        relative = np.abs(z["tail"] - full) / (1.0 + np.abs(full))
    if not np.isfinite(relative[keep]).all():
        raise ValueError("Displaced margin outside FP64 range")
    errors = np.where(keep, relative, 0.0)
    signs = keep & (np.sign(z["tail"]) != np.sign(full))
    numerical = errors > TOL[name]
    prefix, peak = z["prefix"], z["peak"]
    checks = {
        "sourceConstant": _constant(z["h"]),
        "exitConstant": _constant(z["g"]),
        "amplitudeConstant": _constant(z["amp"]),
        "sourceMatches": z["h"][0].tobytes() == z["h"][1].tobytes(),
        "amplitudeMatches": z["amp"][0].tobytes() == z["amp"][1].tobytes(),
        "exitChanged": bool(len(changed)),
        "rowOrder": np.array_equal(z["keep"], keep),
        "callsThrough11": bool((calls[:, :, :12] == 8).all()),
        "callsFrom12": bool((calls[:, :, 12:] == counts[None, :, None]).all()),
        "zeroDroppedScores": bool((z["tail"][~keep] == 0).all()),
        "sameSigns": not signs.any(),
        "withinTolerance": not numerical.any(),
        "commonPrefix": bool((prefix == prefix[0, 0]).all()),
        "fullAbovePrefix": bool((peak[:, -1] > prefix[:, -1]).all()),
        "everyProperSubsetAtPrefix": bool((peak[:, :-1] == prefix[:, :-1]).all()),
    }
    result = {
        "passed": all(checks.values()),
        "checks": checks,
        "activeRows": active.tolist(),
        "changedRows": changed.tolist(),
        "maxRelativeError": float(errors.max()),
        "tolerance": TOL[name],
        "sameMask": _gains(peak[0] - peak[1]),
        "byKept": _bounds(peak[0], peak[1], counts),
    }
    for i, path in enumerate(paths):
        result[path] = {
            "prefixRange": _range(prefix[i]),
            "suffixRange": _range(z["suffix"][i]),
            "fullPeak": int(peak[i, -1]),
            "minimumPeak": int(peak[i].min()),
            "properSubsetFailures": int((peak[i, :-1] != prefix[i, :-1]).sum()),
            "marginComparisons": int(keep[i, :-1].sum()),
            "maxRelativeError": float(errors[i].max()),
            "signFailures": int(signs[i].sum()),
            "errorFailures": int(numerical[i].sum()),
            "totalRowLayers": sum(map(int, calls[i].ravel())),
        }
    return result
