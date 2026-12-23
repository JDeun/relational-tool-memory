"""R8551. Paired times and original 8,192-case accuracy at the timed weights."""

import numpy as np
import rtm_repair_memodaykeys_data as prior
import rtm_repair_memodayprofile_data as data
import rtm_repair_memodayprofile_stats as stats


def correct_rate(raw, target):
    """Descriptive only. Score only actual requests serviced during timing."""
    rates = []
    for k in data.SETTINGS:
        b = k[-1]
        rows = target[raw["p" + b], raw["o" + b]]
        hits = (raw[k + "Pred"] == rows[:, None, :]).sum(axis=(0, 2))
        rates.append(hits * 1000 / raw[k][:, :, 0].sum(0))
    return np.stack(rates)


def report():
    frozen = data.read(8550)
    target = prior.read(8544)["target"]
    raw = [data.read(n) for n in (8548, 8549)]
    summary = [stats.summarize(x) for x in raw]
    out = {k: np.stack([s[k] for s in summary]) for k in summary[0]}
    out.update({k: frozen[k] for k in ("matches", "valid")})
    out["accuracy"] = (frozen["reference"] == target).mean(axis=(-2, -1))
    out["correctPerSecond"] = np.stack([correct_rate(x, target) for x in raw])
    out["readerBytes"] = np.stack([x["weightBytes"] + x["centerBytes"] for x in raw])
    out["cacheBytes"] = np.array(
        [[x[k + "CacheBytes"] for k in data.SETTINGS] for x in raw]
    )
    pairs = np.array(stats.COMPARISONS)
    out["eligible"] = out["valid"][..., pairs].all(-1)
    lo, hi = out["interval"].transpose(3, 0, 1, 2)
    out["clear"] = out["eligible"] & (np.abs(out["change"]) > 5) & ((lo > 0) | (hi < 0))
    return {
        "run": 8551,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8544, 8548, 8549, 8550)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "settings": data.SETTINGS,
        "contrasts": stats.COMPARISONS,
        "bootstrap": stats.SEED,
        "layout": "Model, setting, arm or contrast. Batch p50/p95 ms. Request rate per second and CPU ms per request. CUDA allocator peak in MiB. Relative wall total change and paired percentile limits in percent. Interpret only eligible contrasts. Reader bytes include required centers and exclude shared backbone and utilities. Accuracy covers 8192 rows, first seed. Supplementary correctPerSecond counts correct timed requests only.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8551, "score"), *report())
