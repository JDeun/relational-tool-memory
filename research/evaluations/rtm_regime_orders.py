"""R769. Hold action times and source assignments fixed, changing encounter order only."""

import json
from pathlib import Path

import numpy as np
import rtm_regime_trial as regime
import torch

from rtm_model.revision_evidence import digest

trial, b, pop = regime.trial, regime.b, regime.pop
ROOT = Path("research/results")


def read():
    archive = b.fresh.read(ROOT / "rtm-autoresearch-756-regime-evidence.json.gz")
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rows = []
    observed = []
    for run in regime.RUNS:
        trial.select_fixture(run)
        groups = data["groups"][str(run)]
        for pair, *_ in regime.streams(weights, groups, None):
            rows.append([arm[0] for arm in pair])
        for scope in groups:
            meta = scope["meta"]
            packets = archive["outcomes"][meta["name"]]
            observed.append(
                [
                    trial.verified_outcome(meta, item, packet, archive["seal"], scope["split"])
                    for item, packet in zip(scope["rows"], packets, strict=True)
                ]
            )
    ref = json.loads((ROOT / "rtm-autoresearch-756-regime.json").read_bytes())
    assert ref["seal"] == archive["seal"]
    return np.asarray(rows), np.asarray(observed), ref


def study(records, observed, ref):
    original, masks = regime.assignments()
    rng = np.random.default_rng(76901)
    order = np.stack([original] + [rng.permutation(32) for _ in range(1024)])
    assert len(np.unique(order, axis=0)) == 1025
    labels = observed[order]
    accepted = np.ones(1024, dtype=bool)
    table = {}
    for name, mask in masks.items():
        panel = records[order, mask.astype(int)]
        last = panel[:, :, -1, 3]
        starts = {
            "constant": pop.starting_trust(last),
            "half": 0.5,
            "reset": regime.population.switch.shift.reset(last),
            "candidate": regime.population.mixture(last),
        }
        loss = {key: ((pop.estimate(panel, value) - labels) ** 2).mean(-1) for key, value in starts.items()}
        full = {key: v.mean(1) for key, v in loss.items()}
        reference = ref["regimes"][name]
        for key, v in full.items():
            assert abs(v[0] - reference["brier"][key]) < 1e-12
        row = {}
        if name in ("original", "swapped", "mixed"):
            baseline = "half" if name == "mixed" else "constant"
            passed = full["candidate"] <= full[baseline] + 0.0005
        else:
            first = {key: v[:, 16:24].mean(1) for key, v in loss.items()}
            for key, v in first.items():
                assert abs(v[0] - reference["firstEight"][key]) < 1e-12
            gain = first["constant"] - first["candidate"]
            passed = (
                (gain > 0) if name.startswith("partial") else (gain >= 0.002) & (full["candidate"] <= full["half"])
            )
            row["earlyGainQuantiles"] = np.quantile(gain[1:], [0.1, 0.5, 0.9]).tolist()
        assert bool(passed[0]) == reference["pass"]
        row.update(passRate=float(passed[1:].mean()), passed=int(passed[1:].sum()))
        accepted &= passed[1:]
        table[name] = row
    return {
        "run": 769,
        "source": ref["seal"],
        "permutations": 1024,
        "scopes": 32,
        "observedTargets": 2048,
        "conditions": table,
        "passAll": int(accepted.sum()),
        "rateAll": float(accepted.mean()),
        "stable": bool(accepted.mean() >= 0.8 and min(table[k]["passRate"] for k in ("fall", "rise")) >= 0.8),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(study(*read()))
