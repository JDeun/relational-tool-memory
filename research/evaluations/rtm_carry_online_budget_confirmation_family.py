"""R5496. Family sensitivity of the two contributions in the registered R5399 trial."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

PUBLICATION = "cbb688981192a769db081e5b4485e7f04eccbe73"
SEAL = "a86ea9ea84407766caf7d40c0eca410444a4141414cf70f40ae84c901b2ef815"
ROOT = Path(__file__).resolve().parents[1] / "results"
TRIAL = ROOT / "rtm-autoresearch-5473-confirmation-trial.json"
FAMILIES = ["notice_peer", "notice_partition", "pair_prospective", "pair_probe"]
METHODS = ["low/interval", "low/off", "low/direct", "low/other", "high/interval", "high/off", "high/direct", "high/other", "interval", "off", "common", "direct", "other", "sham", "bilinear", "old_prev_matched", "old_prev_off", "old_prev_direct", "old_prev_other", "old_prev_odds", "first", "gap/interval", "gap/matched", "gap/other", "full/interval", "ignore/interval"]


def examine(blocks):
    x = np.asarray(blocks, dtype=float)
    if (
        x.shape != (2, 4, 4, 2, 2, 2, 26)
        or not np.isfinite(x).all()
        or x[..., 20].any()
    ):
        raise ValueError("Invalid block layout or reference")
    residual = x[..., :4] + x[..., 4:8] - x[..., [8, 9, 11, 12]] - x[..., 15:19]
    error = np.abs(residual).max()
    if error > 1e-12:
        raise ValueError("Branches do not partition the registered contrasts")
    # Keep the original denominator. No reweighting by realized branch frequencies.
    low = x[..., 8] - x[..., 25]
    high = x[..., 0] - low
    metrics = {
        "smallUse": low,
        "remainingUse": high,
        "vsOff": x[..., 0] - x[..., 1],
        "vsDirect2": x[..., 0] - x[..., 3],
        "vsUnsplitInterval": x[..., 0] - x[..., 8],
        "vsUnsplitMatched": x[..., 0] - x[..., 15],
        "vsReverse": x[..., 0] - x[..., 4],
    }
    result = {}
    for name, values in metrics.items():
        family = values.mean(axis=(1, 3, 4)).transpose(0, 2, 1)
        without = np.stack(
            [np.delete(family, k, axis=2).mean(-1) for k in range(4)], axis=-1
        )
        result[name] = {
            "mean": family.mean(-1).tolist(),
            "family": family.tolist(),
            "without": without.tolist(),
        }
    return {"maxIdentityError": float(error), "metrics": result}


def main():
    raw = TRIAL.read_bytes()
    trial = json.loads(raw)
    if (
        trial["run"] != 5473
        or trial["publication"] != PUBLICATION
        or trial["seal"] != SEAL
        or trial["methods"] != METHODS
        or trial["arms"] != ["Qwen4476", "Gemma4476"]
    ):
        raise ValueError("Wrong trial or method order")
    blocks = np.array(trial["blocks"])
    np.testing.assert_allclose(
        blocks.mean(axis=(0, 1, 2, 3, 4)), trial["means"], rtol=0, atol=1e-12
    )
    return {
        "run": 5496,
        "registration": PUBLICATION,
        "source": sha256(raw).hexdigest(),
        "families": FAMILIES,
        "arms": trial["arms"],
        "environments": trial["environments"],
        "axes": "environment backbone [family or omitted family]",
        "units": "Brier decrease",
        **examine(blocks),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
