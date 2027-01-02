"""R8550. Audit measured responses against the frozen first-seed predictions."""

import numpy as np
import rtm_repair_memodaykeys_data as prior
import rtm_repair_memodayprofile_data as data


def audit(panel, raw, ref):
    if ref.shape != (4, 256, 32):
        raise ValueError("Invalid reference grid")
    for b in ("1", "8"):
        n = 128 if b == "1" else 32
        p, o = (raw[key + b] for key in ("p", "o"))
        if any(
            v.shape != (n, int(b))
            or v.dtype.kind not in "iu"
            or v.min() < 0
            or v.max() >= limit
            for v, limit in ((p, 256), (o, 32))
        ):
            raise ValueError("Mismatched panel dimensions or indices")
        shown = (p * 32 + o).ravel()
        planned = panel["p" + b] * 32 + panel["o" + b]
        if b == "8":
            shown, planned = np.sort(shown), np.sort(planned)
        np.testing.assert_array_equal(shown, planned)
    counts = []
    for key in data.SETTINGS:
        b = key[-1]
        p, o = (raw[k + b] for k in ("p", "o"))
        expected = ref[:, p, o].transpose(1, 0, 2)
        pred = raw[key + "Pred"]
        if (
            pred.shape != expected.shape
            or pred.dtype.kind not in "iu"
            or (pred < 0).any()
            or (pred >= 8).any()
        ):
            raise ValueError("Unexpected timed decisions")
        counts.append((pred == expected).sum(axis=(0, 2)))
        if int(raw[key + "CacheBytes"] > 0) != int(key.startswith("cached")):
            raise ValueError("Unexpected cache lifetime")
    sizes = np.array([128, 256, 128, 256])[:, None]
    matches = np.stack(counts)
    return matches, matches * 1000 >= 999 * sizes


def report():
    panel = data.read(8546)
    prior_pred = prior.read(8543)["prediction"]
    ref = np.stack(
        [prior_pred[j, 0, list(cols)] for j, cols in enumerate(data.INDICES)]
    )
    checks = [audit(panel, data.read(8548 + j), r) for j, r in enumerate(ref)]
    matches, valid = map(np.stack, zip(*checks, strict=True))
    return {
        "run": 8550,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8543, 8546, 8548, 8549)],
        "arms": data.ARMS,
        "indices": data.INDICES,
        "settings": data.SETTINGS,
        "layout": "Count matches with first seed by model, workload, reader. A 99.9 percent minimum applies to each cell.",
    }, {"matches": matches, "valid": valid, "reference": ref}


if __name__ == "__main__":
    data.io.save(data.file(8550, "policy"), *report())
