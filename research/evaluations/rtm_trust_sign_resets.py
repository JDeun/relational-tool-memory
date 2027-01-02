"""R1657. Isolate decision frequency with a fixed set of outcome forecasts."""

import json
from itertools import pairwise

import numpy as np
import rtm_trust_sign_ceiling as ceiling
import torch

data = ceiling.data
seal, b = data.seal, data.b
LOCK = "79a619a10c52bc2b94f70e0e56d36cae4bd5754c831b1fd681b389988bae77ce"
WIDTHS = (16, 8, 4, 2, 1)


def schedules():
    doc = b.fresh.read(seal.panel.PATH)
    held = b.fresh.read(seal.panel.HELD)
    assert (
        seal.digest(held) == seal.transfer.DIGEST
        and seal.digest(doc) == held["observations"]
    )
    result = []
    for v in seal.panel.VERSIONS:
        e = doc["entries"][str(v)]
        rows = [
            ["degraded" in row for row in g["rows"]]
            for run in ("795", "796")
            for g in e["data"]["groups"][run]
        ]
        result.append(np.array(rows)[e["matched"]])
    masks = np.stack(result)
    assert masks.shape == (8, 16, 64) and (masks.sum(-1) == 8).all()
    return masks


def segments(checks, mode):
    for start in (16, 32, 48):
        end = start + 16
        if mode in WIDTHS:
            for t in range(start, end, mode):
                yield t, t + mode, True
        else:
            assert mode in ("reset", "expire")
            left = start
            for t in np.flatnonzero(checks[start:end]) + start:
                if left < t:
                    yield left, t, True
                left = t
                if mode == "expire":
                    yield left, end, False
                    left = end
                    break
            if left < end:
                yield left, end, True


def bounds(p, y, checks, best):
    out = {}
    for mode in (*WIDTHS, "reset", "expire"):
        loss = float(((p[1, :, :16] - y[:, :16]) ** 2).sum())
        gap = 0.0
        n = 0
        count = 0
        for i, flags in enumerate(checks):
            seen = 16
            for t, end, active in segments(flags, mode):
                assert seen == t and t < end
                seen = end
                if active:
                    v, d = ceiling.solve(p[:, i, t:end], y[i, t:end])
                    loss += v
                    gap += d
                    n += 1
                    count += end - t
                else:
                    loss += float(((p[1, i, t:end] - y[i, t:end]) ** 2).sum())
            assert seen == 64
        upper = best - (loss - gap) / y.size
        out[str(mode)] = {
            "segments": n,
            "adjustable": int(count),
            "brier": loss / y.size,
            "gap": gap / y.size,
            "upperVsBest": upper,
            "excluded": upper < 0.0005 - 1e-12,
        }

    def value(k):
        return out[str(k)]["brier"]

    for a, c in pairwise(WIDTHS):
        assert value(a) >= value(c) - 1e-12
    assert (
        value(16) >= value("reset") - 1e-12
        and value("expire") >= value("reset") - 1e-12
    )
    assert value("reset") >= value(1) - 1e-12
    # For binary outcomes, the nearest endpoint is optimal per request.
    oracle = np.where(y, p.max(0), p.min(0))
    np.testing.assert_array_equal(
        p[:, :, :16], np.broadcast_to(p[1, :, :16], p[:, :, :16].shape)
    )
    assert abs(value(1) - np.mean((oracle - y) ** 2)) < 1e-12
    return out


def report():
    path = seal.root / "rtm-autoresearch-1656-ceiling.json"
    assert seal.sha(path) == LOCK
    prior = json.loads(path.read_bytes())
    schedules_all = schedules()
    panels = {}
    for name, start, readers, y, errors, key in data.panels():
        assert prior["archive"] == key and prior["source"] == data.LOCK
        ref = prior["panels"][name]
        checks = schedules_all[start : start + 4].reshape(64, 64)
        rows = {}
        cache = {}
        for m, (options, sign, obs) in readers.items():
            data.gains(options, sign, obs, y)
            p = options[..., 1].sum(-1)
            k = p.tobytes()
            if k not in cache:
                cache[k] = bounds(p, y, checks, errors[ref["best"]])
            rows[m] = cache[k]
            assert abs(rows[m]["16"]["brier"] - ref["rows"][m]["free"]["brier"]) < 1e-12
            assert rows[m]["expire"]["brier"] <= errors[m + "_expire"] + 1e-12
        panels[name] = {
            "best": ref["best"],
            "bestBrier": errors[ref["best"]],
            "rows": rows,
            "checksAfter16": int(checks[:, 16:].sum()),
            "distinctChoices": len(cache),
        }
    return {
        "run": 1657,
        "newTargets": 0,
        "source": data.LOCK,
        "parent": LOCK,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
