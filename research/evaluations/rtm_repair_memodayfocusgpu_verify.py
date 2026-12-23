"""R9300. Audit GB10 readout timing, incremental CUDA allocation and energy."""

import numpy as np
import rtm_repair_memodayfocusgpu_measure as m
from rtm_repair_memodayfocuslayout_verify import check as check_layout

eq = np.testing.assert_array_equal


def _resources(raw, hits):
    for key, shape in (
        ("baseline", (24, 9)),
        ("peak", (24, 9)),
        ("energyOrder", (4, 9)),
        ("counter", (4, 9, 2)),
        ("energyWall", (4, 9)),
    ):
        if raw[key].dtype != np.int64 or raw[key].shape != shape:
            raise ValueError(f"Invalid GPU measurement {key}")
    if (raw["baseline"] < 0).any() or (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid base or peak CUDA allocation")
    if (raw["energyWall"] <= 0).any() or (hits <= 0).any():
        raise ValueError(
            "Expected positive energy measurement durations and hit counts"
        )

    # Subtract the baseline of the same invocation before comparing peaks.
    extra = np.zeros(9, dtype=np.int64)
    for base, peak in zip(raw["baseline"], raw["peak"], strict=True):
        extra = np.maximum(extra, peak - base)

    # Replay the physical order, including gaps between segments and rounds.
    # An unchanged counter invalidates just that arm's energy estimate.
    rng = np.random.default_rng(929802)
    previous = 0
    valid = np.ones(9, dtype=bool)
    total = [0] * 9
    for i, order in enumerate(raw["energyOrder"]):
        eq(order, rng.permutation(9))
        for arm in order:
            start, end = map(int, raw["counter"][i, arm])
            if start < previous or end < start:
                raise ValueError("Negative or decreasing cumulative GPU energy")
            previous = end
            if end == start:
                valid[arm] = False
            total[arm] += end - start

    energy = np.zeros(9, dtype=np.float64)
    for arm in np.flatnonzero(valid):
        energy[arm] = total[arm] / (4 * 1024 * int(hits[arm]))
    return {"peakBytes": extra, "energyValid": valid, "energyMj": energy}


def check(bank, heads, panel, policy, prior, raw, score):
    verified = check_layout(
        bank, heads, panel, policy, prior, raw, score, order=929801, resample=929901
    )
    expected = _resources(raw, score["hits"])
    for key, value in expected.items():
        actual = score[key]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Invalid GPU summary {key}")
        if key == "energyMj":
            eq(actual[~expected["energyValid"]], 0)
            np.testing.assert_allclose(
                actual, value, rtol=1e-12, atol=0, equal_nan=False, err_msg=key
            )
        else:
            eq(actual, value, err_msg=key)
    return verified | expected


def report():
    stages = (9267, 9269, 9270, 9271, 9272)
    return {
        "run": 9300,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (*stages, 9298, 9299)],
        "layout": "Verified GPU readout decisions, full states, timings and paired intervals. Reconstructed incremental CUDA peaks and device energy per correct decision in recorded execution order.",
    }, check(*(m.focus.read(n) for n in stages), m.read(9298), m.read(9299))


if __name__ == "__main__":
    m.io.save(m.file(9300, "verify"), *report())
