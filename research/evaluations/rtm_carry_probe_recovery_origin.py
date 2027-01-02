"""R1969. Which confirmation preceded the gain after a simulated fault ended?"""

import json

import numpy as np
import rtm_carry_probe_projection_score as projection
import torch

prev = projection.prev
SCORE = "19907cd3ea2d76170dde93420eaafc2bdac453f89c8d1995c82645ff2ba1cacb"
LOCK = "974b6ba61069b195413f8bf43c4cc290c2c29d9c9d3b33f50edf1ad3719b5359"


def partition(lag, phase, matched):
    current = (lag > 0) & matched[..., None] & (phase == 4)
    t = np.arange(lag.shape[-1])
    last = np.where(current, t - lag, 0).astype(int)
    assert (
        last.min() >= 0 and (np.take_along_axis(lag, last, axis=-1)[current] == 0).all()
    )
    # The last confirmation must be the most recent rather than just any earlier hit.
    recent = np.maximum.accumulate(np.where(lag == 0, t, -1), axis=-1)
    np.testing.assert_array_equal(last[current], recent[current])
    at = np.take_along_axis(phase, last, axis=-1)
    groups = {
        "fault": current & (at == 2),
        "recovered": current & (at == 4),
        "other": current & ~np.isin(at, [2, 4]),
    }
    np.testing.assert_array_equal(sum(groups.values()), current)
    return current, groups


def report():
    path = projection.study.PATH.with_name("rtm-autoresearch-1871-projection.json")
    assert prev.b.decoder.sha256_file(path) == SCORE
    raw = json.loads(path.read_bytes())
    assert raw["source"] == LOCK
    f, lag, source = projection.load(LOCK)
    assert source == raw["internal"]
    _, _, matched, y, phase, _ = prev.direct.load()
    current, groups = partition(lag, phase, matched)
    count = int(current.sum())
    assert count == 1280
    p, q = f["keep"], f["mask"]
    rows = {}
    for name in projection.study.READERS:
        h = f[name + "_cause"]
        gain = (p - y) ** 2 - (h - y) ** 2

        def row(mask, gain=gain, h=h):
            selected = mask.sum((1, 2))
            sums = (gain * mask).sum((1, 2))
            parts = []
            for action in ((h != p) & (h != q), (h != p) & (h == q)):
                parts.append(float(gain[mask & action].sum() / count))
            net = float(sums.sum() / count)
            assert abs(sum(parts) - net) < 1e-12
            return {
                "count": int(mask.sum()),
                "histories": int(mask.any(-1).sum()),
                "contribution": net,
                "partial": parts[0],
                "mask": parts[1],
                "leaveOut": [
                    float((sums.sum() - v) / (count - n))
                    for v, n in zip(sums, current.sum((1, 2)), strict=True)
                ],
                "counts": selected.tolist(),
            }

        result = {"all": row(current)} | {k: row(m) for k, m in groups.items()}
        mean = result["all"]["contribution"]
        assert abs(sum(result[k]["contribution"] for k in groups) - mean) < 1e-12
        rows[name] = result
    for name, r in raw["models"].items():
        gain = rows[name]["all"]["contribution"]
        assert abs(gain - r["paired"]["keep"]["faultReturn"]["mean"]) < 1e-12
        for direct in ("linear", "bilinear"):
            observed = r["paired"][direct + "_cause"]["faultReturn"]["mean"]
            assert abs(gain - rows[direct]["all"]["contribution"] - observed) < 1e-12
    return {
        "run": 1969,
        "source": LOCK,
        "score": SCORE,
        "development": True,
        "newTargets": 0,
        "postHoc": True,
        "rows": rows,
        "predictionMet": all(
            rows[m]["fault"]["contribution"] >= 0.5 * rows[m]["all"]["contribution"] > 0
            for m in ("olmo-1b", "qwen-2b")
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
