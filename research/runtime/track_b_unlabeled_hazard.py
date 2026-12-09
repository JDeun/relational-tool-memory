import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from track_b_hidden_stage_revision import episode_data, probabilities
from track_b_moment_initialization import role_signals
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/108"
CONDITIONS = (
    ("nominal", (1, 13), (1, 2), (1, 2)),
    ("shifted", (1, 13), (2, 3), (2, 3)),
    ("reversed", (13, 1), (2, 3), (2, 3)),
    ("unequal", (1, 13), (1, 2), (5, 5)),
)


def verify_moments(hazards, early, late):
    for h, r, s in zip(hazards, early, late, strict=True):
        h, r, s = (Fraction(value, 16) for value in (h, r, s))
        within = across = Fraction(0)
        for old, draw, refreshed, e0, e1, e2 in product((0, 1), repeat=6):
            mass = Fraction(1, 4) * (h if refreshed else 1 - h)
            mass *= (r if e0 else 1 - r) * (r if e1 else 1 - r) * (s if e2 else 1 - s)
            first, second = 1 - 2 * (old ^ e0), 1 - 2 * (old ^ e1)
            current = draw if refreshed else old
            within += mass * first * second
            across += mass * Fraction(first + second, 2) * (1 - 2 * (current ^ e2))
        assert within == (1 - 2 * r) ** 2
        assert across == (1 - h) * (1 - 2 * r) * (1 - 2 * s)


def calibration(rows):
    old = torch.tensor([row["old"] for row in rows], dtype=torch.float64)
    new = torch.tensor([row["clean"] for row in rows], dtype=torch.float64)
    assert all(row.keys() == {"old", "clean"} for row in rows)
    within, across, counts = [], [], []
    for stage in range(2):
        current = new[:, stage, 0] - new[:, stage, 1]
        selected = current != 0
        previous = old[selected, stage]
        assert selected.any()
        within.append((-previous[:, 0] * previous[:, 1]).mean().item())
        across.append(((previous[:, 0] - previous[:, 1]) * 0.5 * current[selected]).mean().item())
        counts.append(selected.sum().item())
    assert sum(counts) == len(rows)
    return {"count": counts, "within": within, "across": across}


def update_rates(stats, previous, common_previous):
    def estimate(a, c, fallback):
        return min(0.99, max(0.01, 1 - a / c)) if c > 0.10 else fallback

    per_stage = [estimate(a, c, old) for a, c, old in zip(stats["across"], stats["within"], previous, strict=True)]
    n = sum(stats["count"])
    a, c = (sum(x * w for x, w in zip(stats[key], stats["count"], strict=True)) / n for key in ("across", "within"))
    pooled = estimate(a, c, common_previous[0])
    return per_stage, [pooled, pooled]


def log_odds_strength(sixteenths):
    rate = torch.tensor(sixteenths, dtype=torch.float64) / 16
    return torch.log((1 - rate) / rate)


def evaluate():
    started = monotonic()
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    fits = {(row["seed"], row["method"]): row for row in archive["fits"]}
    kernels = {seed: -signals["clean"][0] for seed, signals in role_signals(slot_fixture()).items()}
    conditions = []
    for split, hazard, early, late in CONDITIONS:
        verify_moments(hazard, early, late)
        unlabeled, cal_meta = episode_data(f"{split}-cal", 512, early, hazard, domain=DOMAIN, calibration=True, late_rates=late)
        assert sum(cal_meta["calls"].values()) == 5 * cal_meta["episodes"]
        stats = calibration(unlabeled)
        rows, test_meta = episode_data(f"{split}-eval", 1024, early, hazard, domain=DOMAIN, late_rates=late)
        signals = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in ("old", "clean", "dirty", "restored")}
        target = torch.tensor([row["target"] for row in rows])
        assert all(row["query"] == 3 for row in rows)
        oracle = probabilities(log_odds_strength(early), torch.tensor(hazard, dtype=torch.float64) / 16,
                               signals["old"], signals["clean"], late_strength=log_odds_strength(late))[:, 3, 1]
        report = {"split": split, "lateNoiseSixteenths": list(late), "calibration": cal_meta, "moments": stats,
                  "evaluation": test_meta, "oracleBrier": (2 * (oracle - target).square()).mean().item(), "runs": []}
        for seed, kernel in kernels.items():
            stage, common, direct = (fits[seed, arm] for arm in ("perStage", "pooled", "directPerStage"))
            adapted, pooled = update_rates(stats, stage["hazard"], common["hazard"])
            direct_adapted, _ = update_rates(stats, direct["hazard"], common["hazard"])
            options = {"frozenPerStage": (stage, stage["hazard"], kernel), "frozenPooled": (common, common["hazard"], kernel),
                       "adaptivePerStage": (stage, adapted, kernel), "adaptivePooled": (stage, pooled, kernel),
                       "directAdaptive": (direct, direct_adapted, 1)}
            run = {"seed": seed, "adaptedHazard": adapted, "adaptedPooledHazard": pooled}
            for method, (model, rates, scale) in options.items():
                args = (torch.tensor(model["strength"], dtype=torch.float64), torch.tensor(rates, dtype=torch.float64))
                p = {key: probabilities(*args, signals["old"] * scale, signals[key] * scale)[:, 3, 1]
                     for key in ("clean", "dirty", "restored")}
                run[method] = {key: (2 * (value - target).square()).mean().item() for key, value in p.items()}
                run[method]["repairError"] = (p["clean"] - p["restored"]).abs().max().item()
            report["runs"].append(run)
        report["medianBrier"] = {method: median(run[method]["clean"] for run in report["runs"]) for method in options}
        conditions.append(report)

    reversed_scores = conditions[2]["medianBrier"]
    passes_reversal = (reversed_scores["frozenPerStage"] - reversed_scores["adaptivePerStage"] >= 0.03 and
                       reversed_scores["adaptivePooled"] - reversed_scores["adaptivePerStage"] >= 0.01)
    passes_stationary = all(row["medianBrier"]["adaptivePerStage"] - row["medianBrier"]["frozenPerStage"] <= 0.015
                            for row in conditions[:2])
    passes_direct = all(row["medianBrier"]["adaptivePerStage"] - row["medianBrier"]["directAdaptive"] <= 0.02
                        for row in conditions[:3])
    passes_repair = all(run["adaptivePerStage"]["repairError"] <= 1e-6 for row in conditions for run in row["runs"])
    assert monotonic() - started <= 120
    return {"run": "108", "keepAdaptive": passes_reversal and passes_stationary and passes_direct and passes_repair,
            "passesReversal": passes_reversal, "passesStationary": passes_stationary, "passesDirect": passes_direct,
            "passesRepair": passes_repair, "conditions": conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(evaluate(), parser.parse_args().verify)
