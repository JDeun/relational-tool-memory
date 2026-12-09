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


DOMAIN = "rtm/hidden-stage-revision/109"
CONDITIONS = (
    ("nominal", (1, 13), (1, 2), (1, 2), False),
    ("unequal", (1, 13), (1, 2), (5, 5), False),
    ("reversedUnequal", (13, 1), (1, 2), (5, 5), False),
    ("correlated", (1, 13), (1, 2), (5, 5), True),
)


def verify_moments(hazard, early, late, shared):
    for h, r, s in zip(hazard, early, late, strict=True):
        h, r, s = (Fraction(value, 16) for value in (h, r, s))
        total = within_old = within_new = across = Fraction(0)
        for old, draw, refreshed, e0, e1, e2, e3 in product((0, 1), repeat=7):
            if shared and e2 != e3:
                continue
            mass = Fraction(1, 4) * (h if refreshed else 1 - h)
            mass *= (r if e0 else 1 - r) * (r if e1 else 1 - r) * (s if e2 else 1 - s)
            if not shared:
                mass *= s if e3 else 1 - s
            current = draw if refreshed else old
            a, b = 1 - 2 * (old ^ e0), 1 - 2 * (old ^ e1)
            c, d = 1 - 2 * (current ^ e2), 1 - 2 * (current ^ e3)
            total += mass
            within_old += mass * a * b
            within_new += mass * c * d
            across += mass * Fraction((a + b) * (c + d), 4)
        assert total == 1
        assert within_old == (1 - 2 * r) ** 2
        assert within_new == (1 if shared else (1 - 2 * s) ** 2)
        assert across == (1 - h) * (1 - 2 * r) * (1 - 2 * s)


def calibration(rows):
    assert all(row.keys() == {"old", "clean"} for row in rows)
    old, new = (torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in ("old", "clean"))
    observed = new.abs().sum(dim=2)
    assert ((observed == 0) | (observed == 2)).all() and (observed.sum(dim=1) == 2).all()
    counts, within_old, within_new, across = [], [], [], []
    for stage in range(2):
        selected = observed[:, stage] == 2
        assert selected.any()
        a, b = old[selected, stage].T
        c, d = new[selected, stage].T
        counts.append(selected.sum().item())
        within_old.append((-a * b).mean())
        within_new.append((-c * d).mean())
        across.append(((a - b) * (c - d)).mean() / 4)
    return counts, torch.stack(within_old), torch.stack(within_new), torch.stack(across)


def readout_params(method, fit, stats):
    _, within_old, within_new, across = stats
    frozen_strength = torch.tensor(fit["strength"], dtype=torch.float64)
    frozen_hazard = torch.tensor(fit["hazard"], dtype=torch.float64)
    first = last = frozen_strength
    hazard = frozen_hazard
    if method in ("noiseOnly", "joint", "direct"):
        def strength(moment):
            noise = ((1 - moment.clamp_min(0).sqrt()) / 2).clamp(0.01, 0.49)
            return torch.where(moment > 0.06, -torch.logit(noise), frozen_strength)

        first, last = strength(within_old), strength(within_new)
    if method == "sharedNoise":
        estimate = 1 - across / within_old.clamp_min(0.10)
        hazard = torch.where(within_old > 0.10, estimate.clamp(0.01, 0.99), frozen_hazard)
    elif method in ("joint", "direct"):
        denominator = (within_old.clamp_min(0.06) * within_new.clamp_min(0.06)).sqrt()
        estimate = 1 - across / denominator
        hazard = torch.where((within_old > 0.06) & (within_new > 0.06), estimate.clamp(0.01, 0.99), frozen_hazard)
    return first, hazard, last


def predict(method, fit, scale, stats, signals):
    first, hazard, last = readout_params(method, fit, stats)
    p = {key: probabilities(first, hazard, signals["old"] * scale, signals[key] * scale, late_strength=last)[:, 3, 1]
         for key in ("clean", "dirty", "restored")}
    return p, {"earlyStrength": first.tolist(), "lateStrength": last.tolist(), "hazard": hazard.tolist()}


def evaluate():
    started = monotonic()
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    fits = {(row["seed"], row["method"]): row for row in archive["fits"]}
    kernels = {seed: -signals["clean"][0] for seed, signals in role_signals(slot_fixture()).items()}
    methods = ("frozen", "sharedNoise", "noiseOnly", "joint", "direct")
    conditions = {}
    for split, hazard, early, late, shared in CONDITIONS:
        verify_moments(hazard, early, late, shared)
        fixture = {"domain": DOMAIN, "late_rates": late, "paired": True, "shared_current_error": shared}
        unlabeled, cal_meta = episode_data(f"{split}-cal", 1024, early, hazard, calibration=True, **fixture)
        assert sum(cal_meta["calls"].values()) == 6 * cal_meta["episodes"]
        stats = calibration(unlabeled)
        count, within_old, within_new, across = stats
        rows, test_meta = episode_data(f"{split}-eval", 1024, early, hazard, **fixture)
        signals = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in ("old", "clean", "dirty", "restored")}
        target = torch.tensor([row["target"] for row in rows])
        assert all(row["query"] == 3 for row in rows)
        report = {"lateNoiseSixteenths": list(late), "sharedCurrentError": shared, "calibration": cal_meta,
                  "moments": {"count": count, "withinOld": within_old.tolist(), "withinNew": within_new.tolist(),
                              "across": across.tolist()},
                  "evaluation": test_meta, "runs": []}
        for seed, kernel in kernels.items():
            run = {"seed": seed}
            for method in methods:
                fit = fits[seed, "directPerStage" if method == "direct" else "perStage"]
                p, params = predict(method, fit, 1 if method == "direct" else kernel, stats, signals)
                run[method] = {**params, **{key: (2 * (value - target).square()).mean().item() for key, value in p.items()},
                               "repairError": (p["clean"] - p["restored"]).abs().max().item()}
            report["runs"].append(run)
        report["medianBrier"] = {method: median(run[method]["clean"] for run in report["runs"]) for method in methods}
        conditions[split] = report

    nominal, unequal, reversed_unequal = (conditions[split]["medianBrier"] for split in ("nominal", "unequal", "reversedUnequal"))
    gates = {
        "passesUnequal": all(row["sharedNoise"] - row["joint"] >= 0.02 for row in (unequal, reversed_unequal)),
        "passesReversal": reversed_unequal["noiseOnly"] - reversed_unequal["joint"] >= 0.02,
        "passesNominal": nominal["joint"] - nominal["frozen"] <= 0.015,
        "passesDirect": all(row["joint"] - row["direct"] <= 0.02 for row in (nominal, unequal, reversed_unequal)),
        "passesRepair": all(run["joint"]["repairError"] <= 1e-6 for row in conditions.values() for run in row["runs"]),
    }
    assert monotonic() - started <= 120
    return {"run": "109", "keepJoint": all(gates.values()), **gates, "conditions": conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(evaluate(), parser.parse_args().verify)
