"""R8877. Apply the previously frozen report thresholds to new domains."""

import numpy as np
import rtm_repair_memodaybulletin_data as data
import rtm_repair_memodaynotice_policy as notice

METHODS = notice.METHODS


def policy(scores, direct_scores, math_scores, median):
    """Threshold one model's diagnostics without labels or timed predictions."""
    if (
        median.shape != (2, 2, 8)
        or median.dtype.kind != "f"
        or not np.isfinite(median).all()
    ):
        raise ValueError("Expected a finite threshold per domain, language and reader")
    base = notice.policy(scores, direct_scores, math_scores)
    # R8870 already arranged its training medians by the receiving domain.
    i = np.arange(64)
    threshold = median[i // 32, i % 2]
    rebuild = notice._margin(scores[:, 5:7])
    return {
        "margins": base["margins"],
        "arithmetic": base["arithmetic"],
        "zero": base["pred"],
        "pred": (base["margins"] > threshold[:, :, None, None]).astype(np.int64),
        "rebuild": (rebuild > threshold[:, 2, None, None]).astype(np.int64),
    }


def report():
    median = data.read(8874)["median"]
    if median.shape != (2, 2, 2, 8):
        raise ValueError("Expected frozen thresholds for both models")
    rows = []
    for model, n in enumerate((8875, 8876)):
        raw = data.read(n)
        rows.append(
            policy(raw["scores"], raw["directScores"], raw["mathScores"], median[model])
        )
    return {
        "run": 8877,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8874, 8875, 8876)],
        "methods": METHODS,
        "layout": (
            "R8857 margins and arithmetic. Zero uses the original threshold. "
            "Pred uses the R8874 threshold for each model, domain, language and method. "
            "Rebuild applies the internal threshold to damaged then restored states. "
            "Only margins strictly above threshold yield 1."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8877, "policy"), *report())
