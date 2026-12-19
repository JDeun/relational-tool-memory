"""R5365. Isolate selection timing while matching aggregate use of both forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np

REG = "236377839e858bc91e7606ae411f41b2df89b549"
LOCK = "90085ca9016736a55a16121d40976c52a3927927d29f65c4a3318cbb2bf4da3a"
SOURCE = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rtm-autoresearch-5364-stream-switch.json"
)


def isolate(rho, switch, reverse, internal, odds):
    if not 0 <= rho <= 1:
        raise ValueError("Invalid usage")
    error = float(np.max(abs(switch + reverse - internal - odds)))
    assert error < 1e-12, error
    matched = rho * internal + (1 - rho) * odds
    diff = (switch - odds) - rho * (internal - odds)
    np.testing.assert_allclose(matched + diff, switch, atol=1e-12, rtol=0)
    return np.stack([matched, diff], -1), error


def report(path=SOURCE):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == LOCK
    d = json.loads(raw)
    ids = [d["methods"].index(m) for m in ("switch", "reverse", "prior", "odds")]
    result = {}
    error = 0.0
    for k, (live, internal, *_) in d["totals"].items():
        rho = internal / live
        row = {"fraction": rho}
        for n in ("blocks", "gains"):
            data = np.array(d[n][k])
            values, err = isolate(rho, *[data[..., j] for j in ids])
            error = max(err, error)
            row[n] = values.tolist()
        np.testing.assert_allclose(
            np.mean(row["blocks"], 0), row["gains"][0], rtol=0, atol=1e-12
        )
        result[k] = row
    x = np.stack([row["gains"] for row in result.values()])
    positive = int((x[:, 0, ..., 1] > 1e-12).sum())
    losses = {
        arm: int((x[:, 1:, :, j, 0] < -1e-12).sum()) for j, arm in enumerate(d["arms"])
    }
    better = all(d["losses"][k] < v for k, v in losses.items())
    return {
        "run": 5365,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "arms": d["arms"],
        "rates": d["rates"],
        "windows": d["windows"],
        "fields": ["matched", "timing"],
        "rows": result,
        "positive": positive,
        "error": error,
        "losses": losses,
        "switchLosses": d["losses"],
        "signal": positive == 16 and better,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
