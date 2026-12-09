import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from track_b_hidden_stage_revision import episode_data
from track_b_moment_initialization import role_signals
from track_b_paired_hazard_calibration import calibration, predict
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/111"
EARLY = (1, 2)
CONDITIONS = (
    ("nominal", (1, 13), (1, 2), 1024, False),
    ("mixed", (1, 13), (5, 5), 256, False),
    ("reversedMixed", (13, 1), (5, 5), 256, False),
    ("commonCause", (1, 13), (5, 5), 256, True),
    ("sameContext", (1, 13), (5, 5), 0, False),
)
METHODS = ("joint", "collapseOnly", "momentsOnly", "grouped", "directGrouped")


def verify_nonidentification():
    r = Fraction(1, 8)
    key = (0, 0, 1, 1)
    laws, posteriors = [], []
    for h, s in ((Fraction(1, 4), Fraction(1, 4)), (Fraction(1, 2), Fraction(1, 8))):
        observed = defaultdict(Fraction)
        current_one = Fraction(0)
        for old, refresh, drawn, e0, e1, e2 in product((0, 1), repeat=6):
            p = Fraction(1, 4) * (h if refresh else 1 - h)
            p *= (r if e0 else 1 - r) * (r if e1 else 1 - r) * (s if e2 else 1 - s)
            current = drawn if refresh else old
            pattern = old ^ e0, old ^ e1, current ^ e2, current ^ e2
            observed[pattern] += p
            if pattern == key and current == 1:
                current_one += p
        assert sum(observed.values()) == 1
        laws.append(dict(observed))
        posteriors.append(current_one / observed[key])
    assert laws[0] == laws[1]
    assert posteriors == [Fraction(21, 64), Fraction(91, 128)]
    return {"pattern": list(key), "patternProbability": str(laws[0][key]),
            "currentOnePosteriors": [str(p) for p in posteriors], "matchingPatterns": len(laws[0])}


def episodes(split, hazard, late, separate, cross_shared, *, support_only, domain=DOMAIN, control_rates=None):
    rows, metadata, same = [], {}, []
    for context, count in (("split", separate), ("shared", 1024 - separate)):
        if count == 0:
            continue
        current_rows, meta = episode_data(f"{split}-{context}", count, EARLY, hazard, domain=domain,
                                          calibration=support_only, late_rates=late, paired=True,
                                          shared_current_error=cross_shared or context == "shared", control_rates=control_rates)
        if support_only:
            assert sum(meta["calls"].values()) == 6 * count
        rows.extend(current_rows)
        metadata[context] = meta
        same.extend([context == "shared"] * count)
    return rows, metadata, torch.tensor(same)


def evaluate():
    started = monotonic()
    witness = verify_nonidentification()
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    fits = {(row["seed"], row["method"]): row for row in archive["fits"]}
    kernels = {seed: -signals["clean"][0] for seed, signals in role_signals(slot_fixture()).items()}
    conditions = {}
    for split, hazard, late, separate, cross_shared in CONDITIONS:
        support, support_meta, same = episodes(f"{split}-cal", hazard, late, separate, cross_shared, support_only=True)
        all_stats = calibration(support)
        counts, within_old, within_new, across = all_stats
        independent = [row for row, shared in zip(support, same.tolist(), strict=True) if not shared]
        distinct_counts, _, between, _ = calibration(independent) if independent else (
            [0, 0], None, torch.zeros_like(within_new), None
        )
        grouped_stats = counts, within_old, between, across
        rows, test_meta, same = episodes(f"{split}-eval", hazard, late, separate, cross_shared, support_only=False)
        assert all(row["query"] == 3 for row in rows)
        signals = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in ("old", "clean", "dirty", "restored")}
        weight = torch.where(same[:, None, None], 0.5, 1)
        grouped = {key: value if key == "old" else value * weight for key, value in signals.items()}
        target = torch.tensor([row["target"] for row in rows])
        report = {"lateNoiseSixteenths": list(late), "crossContextSharedError": cross_shared, "calibration": support_meta,
                  "evaluation": test_meta, "moments": {"count": counts, "crossContextCount": distinct_counts,
                                                       "withinOld": within_old.tolist(), "withinCurrent": within_new.tolist(),
                                                       "betweenContexts": between.tolist(), "acrossEpochs": across.tolist()}, "runs": []}
        for seed, kernel in kernels.items():
            slot_fit, direct_fit = (fits[seed, method] for method in ("perStage", "directPerStage"))
            options = (
                (slot_fit, kernel, all_stats, signals),
                (slot_fit, kernel, all_stats, grouped),
                (slot_fit, kernel, grouped_stats, signals),
                (slot_fit, kernel, grouped_stats, grouped),
                (direct_fit, 1, grouped_stats, grouped),
            )
            run, forecasts = {"seed": seed}, {}
            for method, (fit, scale, stats, inputs) in zip(METHODS, options, strict=True):
                p, params = predict("joint", fit, scale, stats, inputs)
                forecasts[method] = p
                run[method] = {**params, **{key: (2 * (value - target).square()).mean().item() for key, value in p.items()},
                               "repairError": (p["clean"] - p["restored"]).abs().max().item()}
            run["predictionDifference"] = max((forecasts["joint"][key] - value).abs().max().item()
                                              for key, value in forecasts["grouped"].items())
            report["runs"].append(run)
        report["medianBrier"] = {method: median(run[method]["clean"] for run in report["runs"]) for method in METHODS}
        conditions[split] = report

    primary = [conditions[split]["medianBrier"] for split in ("nominal", "mixed", "reversedMixed")]
    gates = {
        "passesMixed": all(row["joint"] - row["grouped"] >= 0.02 for row in primary[1:]),
        "passesCollapse": primary[2]["collapseOnly"] - primary[2]["grouped"] >= 0.01,
        "passesNominal": all(run["predictionDifference"] <= 1e-12 for run in conditions["nominal"]["runs"]),
        "passesDirect": all(row["grouped"] - row["directGrouped"] <= 0.02 for row in primary),
        "passesRepair": all(run["grouped"]["repairError"] <= 1e-6 for row in conditions.values() for run in row["runs"]),
    }
    assert monotonic() - started <= 120
    return {"run": "111", "keepGrouped": all(gates.values()), **gates, "nonidentification": witness, "conditions": conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(evaluate(), parser.parse_args().verify)
