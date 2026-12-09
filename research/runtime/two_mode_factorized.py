import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import time

import torch

from m4_fit_torch import projected_fit


def observed(histories):
    signals = []
    for rows in histories:
        ordered = sorted(rows, key=lambda row: row["x"][:2])
        assert [row["x"][:2] for row in ordered] == [[2, 2], [2, 3], [3, 2], [3, 3]]
        assert all(row["y"] in (0, 4) for row in ordered)
        signals.append([1 if row["y"] == 4 else -1 for row in ordered])
    return torch.tensor(signals, dtype=torch.float64).reshape(-1, 2, 2)


def probabilities(params, signals, arm):
    first, second = (signals * params[:4].reshape(2, 2)).sum(dim=2).unbind(dim=1)
    interaction = first * second if arm != "additive" else torch.zeros_like(first)
    support = torch.stack((torch.ones_like(first), first, second, interaction), dim=1) @ params[4:8]
    gain = params[8:] if arm == "queryTable" else torch.outer(params[8:10], params[10:12]).flatten()
    p = torch.sigmoid(support[:, None] * gain)
    return 0.99 * torch.stack((1 - p, p), dim=-1) + 0.00485


def initial(seed, domain="rtm/two-mode/094"):
    draws = [hashlib.sha256(f"{domain}/{seed}/{i}".encode()).digest() for i in range(12)]
    return torch.tensor([1.5 * int.from_bytes(draw[:2], "big") / 65536 - 0.75 for draw in draws], dtype=torch.float64)


def brier(p, weights):
    errors = (p[:, None, :] - torch.eye(2, dtype=p.dtype)).square().sum(dim=2) + 3e-8
    return (weights * errors).sum().item()


def experiment():
    started = time.monotonic()
    research = Path(__file__).resolve().parents[1]
    fixture = json.loads(subprocess.check_output(["node", str(research / "reference/two-mode-memory-pilot.mjs"), "--fixture"],
                                                timeout=60))
    reference = json.loads((research / "results/rtm-autoresearch-093.json").read_text())
    assert fixture["trainingDigest"] == reference["trainingDigest"]
    counts = torch.tensor(fixture["counts"], dtype=torch.float64)[..., [0, 4]]
    assert counts.shape == (16, 3, 2) and counts.sum() == 3072
    signals = observed(fixture["histories"])
    restored_signals = observed(fixture["restored"])
    assert all(a[0]["revision"] != b[0]["revision"] for a, b in zip(fixture["histories"], fixture["restored"], strict=True))
    dirty_signals = signals.clone()
    dirty_signals[:, 0, 0] *= -1
    arms = ("bilinear", "additive", "queryTable")
    distributions = fixture["distributions"]
    splits = [{"noise": d["noise"], "phase093": ref["phase"], "runs": []}
              for d, ref in zip(distributions, reference["splits"], strict=True)]
    training = []
    for seed in (11, 23, 47):
        for arm in arms:
            def loss(params):
                p = probabilities(params, signals, arm)[:, :3]
                return -(counts * p.log()).sum() / 3072 + 0.00005 * params.square().mean()

            fit = projected_fit(initial(seed), {"forward": 1, "gradient": 2}, 5504, loss)
            training.append({"seed": seed, "arm": arm, **fit["training"]})
            params = torch.tensor(fit["params"], dtype=torch.float64)
            clean, dirty, restored = (probabilities(params, state, arm)[:, 3]
                                      for state in (signals, dirty_signals, restored_signals))
            repair_error = (restored - clean).abs().max().item()
            assert repair_error == 0
            for result, distribution in zip(splits, distributions, strict=True):
                weights = torch.tensor(distribution["weights"], dtype=torch.float64)
                assert result["noise"] == distribution["noise"] and weights.sum() == 1
                result["runs"].append({"seed": seed, "arm": arm, "brier": brier(clean, weights),
                                       "dirty": brier(dirty, weights), "restored": brier(restored, weights),
                                       "repairError": repair_error})

    for result in splits:
        result.update({arm: median(row["brier"] for row in result["runs"] if row["arm"] == arm) for arm in arms})
    keep = all(row["additive"] - row["bilinear"] >= 0.05 and row["bilinear"] - row["phase093"] <= 0.02 for row in splits)
    keep_query = all(row["queryTable"] - row["bilinear"] >= 0.05 for row in splits)
    assert time.monotonic() - started <= 60
    return {"run": "094", "trainingDigest": fixture["trainingDigest"], "trainEpisodes": 3072,
            "keepInteraction": keep, "keepQueryFactorization": keep_query, "splits": splits, "training": training}


def verify_or_print(report, expected):
    if expected:
        def rounded(value):
            if isinstance(value, dict):
                return {k: rounded(v) for k, v in value.items()}
            if isinstance(value, list):
                return [rounded(v) for v in value]
            return round(value, 9) if isinstance(value, float) else value

        assert rounded(report) == rounded(json.loads(expected.read_text()))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
