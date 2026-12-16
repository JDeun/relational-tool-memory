"""Post-hoc prevalence sensitivity for two registered sets of independent scopes."""

from pathlib import Path

import numpy as np
import rtm_excursion_trial as trial
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as provider
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest


def differences(path, runs):
    record = fresh.read(path)
    sealed, seal = record["sealed"], record["seal"]
    assert digest(sealed) == seal
    data = sealed["data"]
    samples = {}
    for index, run in enumerate(runs):
        provider.select_fixture(run)
        scopes = data["groups"][str(run)]
        assert len(scopes) == 16
        deltas = []
        for i, scope in enumerate(scopes):
            assert (scope["split"], scope["group"]) == (provider.SPLITS[i // 8], i % 8)
            meta = scope["meta"]
            start = index * 1024 + i * 64
            block = data["cases"][start : start + 64]
            packets = record["outcomes"][meta["name"]]
            gains = []
            for item, row, packet in zip(block, scope["rows"], packets, strict=True):
                assert item["attempt"] == row["query"]["attempt"]
                label = provider.verified_outcome(meta, row, packet, seal, scope["split"])
                p = item["direct"]
                gains.append((p["online"] - label) ** 2 - (p[trial.CANDIDATE] - label) ** 2)
            deltas.append(np.mean(gains))
        samples[run] = np.array(deltas).reshape(2, 8)
    return samples


def estimate(x):
    return {"estimate": float(x.mean()), "interval": np.quantile(x, [0.025, 0.975]).tolist()}


def report():
    root = Path("research/results")
    source = differences(root / "rtm-autoresearch-696-excursion-evidence.json.gz", (696, 697))
    source.update(differences(root / "rtm-autoresearch-701-decoder-evidence.json.gz", (701, 702)))
    rng = np.random.default_rng(70301)
    draws = {k: v[rng.integers(0, 2, (20000, 2, 8)), np.arange(8)].mean((1, 2)) for k, v in source.items()}
    benefit = (draws[696] + draws[701]) / 2
    cost = -(draws[697] + draws[702]) / 2
    gain = float((source[696].mean() + source[701].mean()) / 2)
    loss = float(-(source[697].mean() + source[702].mean()) / 2)
    denominator = benefit + cost
    assert (denominator > 0).all()
    by_prevalence = {}
    for p in (0, 0.1, 0.25, 0.5, 0.75, 1):
        by_prevalence[str(p)] = estimate(p * benefit - (1 - p) * cost) | {"estimate": p * gain - (1 - p) * loss}
    return {
        "run": 703,
        "cases": 4096,
        "scopes": 64,
        "pairedScopeDraws": 20000,
        "benefit": estimate(benefit) | {"estimate": gain},
        "stableCost": estimate(cost) | {"estimate": loss},
        "breakEven": {
            "estimate": loss / (loss + gain),
            "interval": np.quantile(cost / denominator, [0.025, 0.975]).tolist(),
        },
        "targetGain002": {
            "estimate": (loss + 0.002) / (loss + gain),
            "interval": np.quantile((cost + 0.002) / denominator, [0.025, 0.975]).tolist(),
        },
        "byPrevalence": by_prevalence,
    }


if __name__ == "__main__":
    print_report(report())
