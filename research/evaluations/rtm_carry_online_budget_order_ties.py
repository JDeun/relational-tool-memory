"""R5312 numerical audit. Null calibrations give exactly F for every request."""

import json

import numpy as np
import rtm_carry_online_budget_order_penalty as raw

SOURCE = "cfd8c801c6d667a781affd9fcd44ac1ea8d76328dd073b5f32350e8144ceb92e"


def canonical(blocks):
    out = {}
    error = 0.0
    for k, v in blocks.items():
        x = np.asarray(v, dtype=float).copy()
        if x.shape != (16, 2, 2, 14) or not np.isfinite(x).all():
            raise ValueError("Unexpected panel")
        delta = float(np.max(abs(x[..., :7] - x[..., -1:])))
        if delta > 1e-12:
            raise ValueError("Null model differs from F")
        error = max(error, delta)
        x[..., :7] = x[..., -1:]
        out[k] = x.tolist()
    return out, error


def report(path=raw.f.ROOT / "rtm-autoresearch-5312-order-penalty.json"):
    assert raw.f.pred.sha(path) == SOURCE
    ref = json.loads(path.read_text())
    assert tuple(ref["methods"]) == raw.NAMES and raw.NAMES[-1] == "F"
    assert all(ref["grid"][item["chosen"]] is None for item in ref["selection"])
    assert not np.asarray(ref["coefficient"]).any()
    before = raw.prior.summarize(ref["blocks"], raw.NAMES)
    assert before["results"] == ref["results"] and before["critical"] == ref["critical"]
    rows, error = canonical(ref["blocks"])
    after = raw.prior.summarize(rows, raw.NAMES)
    for variants in after["results"].values():
        for group in variants.values():
            for k in (*raw.NAMES[1:7], "F"):
                assert group[k] == [0.0, None, None]
    after["pass"] = after["pass"] and not any(ref["losses"].values())
    return {
        "run": 5312,
        "source": SOURCE,
        "registration": raw.REG,
        "maxRoundoff": error,
        "exploratory": True,
        "losses": ref["losses"],
        "initialWins": before["wins"],
        "initialCritical": before["critical"],
        **after,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
