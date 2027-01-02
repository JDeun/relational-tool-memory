"""R8934. Freeze blind report pairs and both readout heads for a verification trial."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "15705e3179eb2fe4c73287c7912fea28649df307"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("checkedA", "checkedB", "uncertainA", "uncertainB", "stableA", "stableB")


def file(n, label):
    if n not in range(8934, 8941) or label != NAMES[n - 8934]:
        raise ValueError("Unknown verification step")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayimpact-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8934]), PINS[n])


def labels(seeds):
    from rtm_repair_memodayanchorread_data import layout
    from rtm_repair_memodaytransfer_service import labels as clean

    source = np.stack([clean(int(s))["source"] for s in seeds])
    truth = layout()[0]
    return {"source": source, "truth": truth, "target": truth[np.arange(64), :, source]}


def report():
    import rtm_repair_memodayanchorread_data as prior
    import rtm_repair_memodayridgegate_data as fit

    initial = prior.read(8927)
    raw = [prior.read(n) for n in (8929, 8930)]
    result = {k: initial[k] for k in ("questions", "reports", "symbols")}
    for model, panel in zip(MODELS, raw, strict=True):
        for k in ("mean", "scale", "coef", "midMean", "midScale", "midCoef"):
            result[model + "_" + k] = panel[k]
    plain = np.stack([np.stack((r["left"][4], r["right"][4]), -1) for r in raw])
    return {
        "run": 8934,
        "registration": REG,
        "sources": [PINS[k] for k in (8880, 8927, 8929, 8930)],
        "layout": "No unobserved sources. Old ridge heads, 3 confidence levels, 32 public symbol pairs. Scores of the two unedited report rows from method 4, by model and policy.",
    }, result | {"weights": fit.read(8880)["weight"], "plain": plain}


if __name__ == "__main__":
    io.save(file(8934, "data"), *report())
