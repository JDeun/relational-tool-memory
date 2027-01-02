"""R7431. Verify raw single-display ranks and exact execution outcomes."""

import numpy as np
import rtm_repair_apicheck_score as s
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7431, "verify")


def reconstruct(y, lang, rates):
    average = y.sum((2, 3)) / 512
    splits = np.stack(
        [
            np.einsum("mabij,bi->maj", y, (lang == i).astype(float)) / 256
            for i in (0, 1)
        ],
        2,
    )
    gain = average[..., 1] - average[..., 3]
    use = (
        (gain >= 0.02 - 1e-12)
        & (average[..., 1] > average[..., 2])
        & (splits[..., 1] - splits[..., 3] > 0).all(2)
    )
    unique = (
        (average[:, 0, 1] >= average[:, 1, 1] + 0.01 - 1e-12)
        & (gain[:, 0] > gain[:, 1])
        & use[:, 0]
    )
    noisy = np.stack([r * average + (1 - r) * (1 - average) for r in rates])
    return {
        "scores": y,
        "mean": average,
        "language": splits,
        "gain": gain,
        "useful": use,
        "internal": unique,
        "noisy": noisy,
    }


def report():
    from rtm_repair_apibind_numeric import entries as numeric
    from rtm_repair_apibind_text import entries as text
    from rtm_repair_apicheck_check import reference

    z, _, calls, rates = s.inputs()
    np.testing.assert_array_equal(calls, numeric() + text())
    raw, _ = p.inputs()
    y = np.stack([reference(r["logits"]) for r in raw])
    code = 4 * z["event"] + 2 * z["display"] + z["key"]
    np.testing.assert_array_equal(np.sort(code.ravel()), np.arange(512))
    lang = (code // 8) % 2
    expected = reconstruct(y, lang, rates)
    compare(io.load(s.DEST, PINS[7430]), expected)
    prior = io.load(s.src.file(7415, "score"), PINS[7415])
    np.testing.assert_array_equal(
        prior["points"].mean(1)[:, [0, 3]] / 32, expected["mean"][..., 0]
    )
    return {
        "run": 7431,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7411, 7412, 7413, 7415, 7418, 7429, 7430)],
        "layout": "Re-execute all 64 local calls, verify every raw allocation and uniform random expectation. No-execution means agree with R7415.",
    }, {k: expected[k] for k in ("gain", "useful", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
