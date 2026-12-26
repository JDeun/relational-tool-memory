"""R5619. Paired stratified scoring of sealed episode forecasts."""

from itertools import product

import numpy as np

MODELS = ("qwen", "gemma")
PRIMARY = ("first", "off", "counts", "exact", "uncorrected")
ARMS = (
    "hidden",
    *PRIMARY,
    "passive",
    "preMLP",
    "coefficients",
    "write",
    "raw",
    "outer",
    "raw_counts",
    "wrong",
    "restored",
)
TOOLS = ("xml", "ini", "base32", "sqlite-foreign-key")
PROTOCOLS = ("openapi", "mcp")
RISKS = ("0", "0.25")
LENGTHS = ("4", "16")
STRATA = tuple(product(TOOLS, PROTOCOLS, RISKS, LENGTHS))
PER_STRATUM = 64
N = PER_STRATUM * len(STRATA)
REPEATS = 4096
SEED = 5619


def _losses(predictions, y):
    y = np.asarray(y)
    if y.shape != (N,) or y.dtype.kind not in "biu" or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected one binary label per episode.")
    if set(predictions) != set(MODELS):
        raise ValueError("Expected forecasts from both registered models.")
    losses = np.empty((N, len(MODELS), len(ARMS)))
    checks = {}
    for j, model in enumerate(MODELS):
        forecasts = predictions[model]
        if set(forecasts) != set(ARMS):
            raise ValueError(f"Unexpected arms for {model}.")
        checks[model] = {}
        for k, arm in enumerate(ARMS):
            x = np.asarray(forecasts[arm])
            if (
                x.shape not in ((N, 1), (N, 15))
                or x.dtype.kind not in "biuf"
                or not ((0 <= x) & (x <= 1)).all()
            ):
                raise ValueError(f"Invalid probabilities for {model}/{arm}.")
            p = x.astype(np.float64, copy=False)
            # The independent unit is the episode. Average losses across
            # writers and rotations only after scoring each forecast.
            losses[:, j, k] = np.square(p - y[:, None]).mean(axis=1)
            if arm == "hidden":
                hidden = p
            elif arm in ("passive", "restored"):
                field = "passiveError" if arm == "passive" else "restoreError"
                checks[model][field] = float(np.max(np.abs(p - hidden)))
    return losses, checks


def _bootstrap(gains):
    """Draw episode positions once per stratum for both models and all contrasts."""
    rng = np.random.default_rng(SEED)
    result = np.empty((REPEATS, *gains.shape[1:]))
    strata = np.arange(len(STRATA))[:, None]
    # Replicate-major order, with the draw index varying fastest.
    for start in range(0, REPEATS, 64):
        block = result[start : start + 64]
        index = rng.integers(PER_STRATUM, size=(len(block), len(STRATA), PER_STRATUM))
        block[:] = gains[index, strata].mean(axis=2)
    return result


def _groups():
    tool, protocol, risk, length = zip(*STRATA, strict=True)
    pair = tuple(f"{d}/{n}" for d, n in zip(risk, length, strict=True))
    for name, values in (
        ("risk", risk),
        ("length", length),
        ("riskLength", pair),
        ("protocol", protocol),
        ("tool", tool),
        ("leaveOneToolOut", tool),
    ):
        for key in dict.fromkeys(values):
            mask = np.asarray(values) == key
            yield name, key, ~mask if name == "leaveOneToolOut" else mask


def analyze(predictions, y):
    """Score arrays ordered by episode ID. Signed observation checks are external."""
    losses, checks = _losses(predictions, y)
    # i mod 32 is the stratum. All strata contain exactly 64 episodes.
    losses = losses.reshape(PER_STRATUM, len(STRATA), len(MODELS), len(ARMS))
    gains = losses[..., 1 : 1 + len(PRIMARY)] - losses[..., :1]
    samples = _bootstrap(gains)

    def summary(mask):
        brier = losses[:, mask].mean(axis=(0, 1))
        means = gains[:, mask].mean(axis=(0, 1))
        lower, lo, hi = np.quantile(
            samples[:, mask].mean(axis=1), [0.005, 0.025, 0.975], axis=0
        )
        row = {"n": int(mask.sum()) * PER_STRATUM}
        for j, model in enumerate(MODELS):
            row[model] = {
                "brier": dict(zip(ARMS, brier[j].tolist(), strict=True)),
                "gains": {
                    arm: {
                        "mean": float(means[j, k]),
                        "lower005": float(lower[j, k]),
                        "ci95": [float(lo[j, k]), float(hi[j, k])],
                    }
                    for k, arm in enumerate(PRIMARY)
                },
            }
        return row

    doc = summary(np.ones(len(STRATA), dtype=bool))
    doc["bootstrap"] = {
        "seed": SEED,
        "repeats": REPEATS,
        "strata": len(STRATA),
        "perStratum": PER_STRATUM,
        "lowerQuantile": 0.005,
        "ci95Quantiles": [0.025, 0.975],
        "gain": "control Brier minus hidden Brier",
    }
    for model in MODELS:
        row = doc[model]
        row.update(checks[model])
        row["pass"] = all(c["lower005"] > 0 for c in row["gains"].values()) and (
            row["passiveError"] == row["restoreError"] == 0
        )
    doc["pass"] = all(doc[model]["pass"] for model in MODELS)
    doc["by"] = {}
    for name, key, mask in _groups():
        doc["by"].setdefault(name, {})[key] = summary(mask)
    return doc
