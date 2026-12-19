"""R1650. Fixed updates using only signals available at each block boundary."""

import numpy as np
import rtm_trust_repeated_limit as trial
import torch

b, blocks = trial.b, trial.blocks
PATH = trial.score.root / "rtm-autoresearch-1650-sign.npz"
MODES = ("sign", "reverse", "small", "positive", "expire")
PRIMARY = "qwen-2b_sign"


def action(x, mode):
    s = np.sign(x)
    return {
        "sign": 0.1 * s,
        "reverse": -0.1 * s,
        "small": 0.025 * s,
        "positive": 0.1 * (s > 0),
        "expire": 0.1 * s,
    }[mode]


def replay(data, initial, s, expire):
    result = initial.copy()
    for i, row in enumerate(data):
        for j, t in enumerate(blocks.CUTS):
            result[i, t : t + 16] = blocks.shifted(row[j], s[i, j], expire)
    return result


def prepare():
    data, old, signals, legacy = trial.data()
    ref = np.array([row["active"]["joint"] for row in old["paths"]])
    first = old["firstDifference"]["active"]
    fixed = {"off": 0.0, "up": 0.1, "down": -0.1}
    preds = {
        k: replay(data, ref, np.full((128, 3), z), False) for k, z in fixed.items()
    }
    np.testing.assert_allclose(preds["off"], ref, atol=1e-10, rtol=0)
    preds["off"] = ref
    for m, signal in signals.items():
        slots = [
            blocks.surf.baseline.trial.data.ORDER.index(("active", cut))
            for cut in blocks.CUTS
        ]
        raw = np.asarray(signal)[:, slots]
        for mode in MODES:
            value = action(raw, mode)
            for j, cut in enumerate(blocks.CUTS):
                same = np.array(first) >= cut
                np.testing.assert_array_equal(value[::2, j][same], value[1::2, j][same])
            preds[m + "_" + mode] = replay(data, ref, value, mode == "expire")
    preds.update({k: np.asarray(v) for k, v in legacy.items()})
    assert len(preds) == 45 and PRIMARY in preds
    values = np.stack(list(preds.values()))
    assert 0 <= values.min() <= values.max() <= 1
    np.testing.assert_allclose(values.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    for i, t in enumerate(first):
        np.testing.assert_allclose(
            values[:, 2 * i, :t], values[:, 2 * i + 1, :t], atol=1e-10, rtol=0
        )
    return {
        "source": np.array(trial.score.LOCK),
        "names": np.array(list(preds)),
        "predictions": values,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
    print(b.decoder.sha256_file(PATH))
