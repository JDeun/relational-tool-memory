import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from track_b_hidden_stage_revision import probabilities
from track_b_moment_initialization import role_signals
from track_b_paired_hazard_calibration import calibration, readout_params
from track_b_probe_provenance import CONDITIONS, DOMAIN as PREVIOUS_DOMAIN, episodes
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/112"
BOUNDS = ((0.02, 0.98), (0.02, 0.98), (0.01, 0.99))
HETEROGENEOUS = ("heterogeneous", (13, 1), (3, 5), 256, False)


def pattern_probability(x, y, t, a, b, c, d=None):
    if d is None:
        return (1 + x * x * a * b + t * x * y * (a + b) * c) / 8
    return ((1 + x * x * a * b) * (1 + y * y * c * d) + t * x * y * (a + b) * (c + d)) / 16


def verify_pattern_law():
    for h, r, s in ((Fraction(3, 4), Fraction(1, 8), Fraction(5, 16)),
                    (Fraction(0), Fraction(1, 16), Fraction(3, 16)),
                    (Fraction(1), Fraction(1, 16), Fraction(3, 16))):
        for distinct in (False, True):
            law = defaultdict(Fraction)
            for old, redraw, refreshed, e0, e1, e2, e3 in product((0, 1), repeat=7):
                if not distinct and e3:
                    continue
                mass = Fraction(1, 4) * (h if refreshed else 1 - h)
                mass *= (r if e0 else 1 - r) * (r if e1 else 1 - r) * (s if e2 else 1 - s)
                current = redraw if refreshed else old
                bits = (old ^ e0, old ^ e1, current ^ e2)
                if distinct:
                    mass *= s if e3 else 1 - s
                    bits += (current ^ e3,)
                law[tuple(2 * bit - 1 for bit in bits)] += mass
            assert sum(law.values()) == 1
            assert all(p == pattern_probability(1 - 2 * r, 1 - 2 * s, 1 - h, *votes) for votes, p in law.items())


def patterns(width):
    return torch.tensor(list(product((-1, 1), repeat=width)), dtype=torch.float64)


def stage_histograms(rows, shared):
    assert all(row.keys() == {"old", "clean"} for row in rows)
    old, new = (torch.tensor([row[key] for row in rows], dtype=torch.int64) for key in ("old", "clean"))
    histograms = []
    for stage in range(2):
        seen = new[:, stage, 0] != 0
        votes = torch.cat((old[seen, stage], new[seen, stage]), dim=1) * torch.tensor([1, -1, 1, -1])
        assert (votes.abs() == 1).all()
        same_scope, distinct_scope = votes[shared[seen]], votes[~shared[seen]]
        assert (same_scope[:, 2] == same_scope[:, 3]).all()
        bits = (votes + 1) // 2
        same_index = bits[shared[seen], :3] @ torch.tensor([4, 2, 1])
        distinct_index = bits[~shared[seen]] @ torch.tensor([8, 4, 2, 1])
        histograms.append((torch.bincount(same_index, minlength=8), torch.bincount(distinct_index, minlength=16)))
    assert sum(int(same.sum() + distinct.sum()) for same, distinct in histograms) == len(rows)
    return histograms


def grid_fit(same, distinct):
    if not distinct.any():
        return None
    low, high = torch.tensor(BOUNDS, dtype=torch.float64).T
    grid = torch.cartesian_prod(*(torch.linspace(a, b, 17, dtype=torch.float64) for a, b in BOUNDS))
    offsets = torch.cartesian_prod(*(torch.arange(-2, 3) for _ in BOUNDS))
    step = (high - low) / 16
    points = 0
    for resolution in range(3):
        if resolution:
            step = step / 4
            grid = (best + offsets * step).clamp(low, high)
        args = grid[:, :, None].unbind(dim=1)
        p_same = pattern_probability(*args, *patterns(3).T)
        p_distinct = pattern_probability(*args, *patterns(4).T)
        assert (p_same > 0).all() and (p_distinct > 0).all()
        loss = -(p_same.log() * same).sum(dim=1) - (p_distinct.log() * distinct).sum(dim=1)
        winner = loss.argmin()
        best, nll = grid[winner], loss[winner]
        points += len(grid)
    assert points == 5163
    x, y, t = best.tolist()
    return {"oldReliability": x, "lateReliability": y, "retention": t,
            "meanNll": nll.item() / int(same.sum() + distinct.sum()), "evaluatedPoints": points}


def likelihood_parameters(moment_params, estimates):
    first, hazard, last = (value.clone() for value in moment_params)
    for stage, fit in enumerate(estimates):
        if fit is not None:
            first[stage] = 2 * torch.atanh(first.new_tensor(fit["oldReliability"]))
            last[stage] = 2 * torch.atanh(last.new_tensor(fit["lateReliability"]))
            hazard[stage] = 1 - fit["retention"]
    return first, hazard, last


def fit_support(support, shared):
    stats = calibration(support)
    histograms = stage_histograms(support, shared)
    estimates = [grid_fit(*counts) for counts in histograms]
    between = []
    for _, distinct in histograms:
        products = patterns(4)[:, 2:].prod(dim=1)
        between.append((products * distinct).sum() / distinct.sum().clamp_min(1))
    grouped_stats = stats[0], stats[1], torch.stack(between), stats[3]
    return stats, grouped_stats, estimates, [int(distinct.sum()) for _, distinct in histograms]


def evaluate_condition(domain, condition, fits, kernels):
    split, hazard, late, separate, cross_shared = condition
    support, support_meta, shared = episodes(f"{split}-cal", hazard, late, separate, cross_shared, support_only=True, domain=domain)
    stats, grouped_stats, estimates, cross_counts = fit_support(support, shared)
    rows, test_meta, shared = episodes(f"{split}-eval", hazard, late, separate, cross_shared, support_only=False, domain=domain)
    assert all(row["query"] == 3 for row in rows)
    signals = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in ("old", "clean", "dirty", "restored")}
    weight = torch.where(shared[:, None, None], 0.5, 1)
    target = torch.tensor([row["target"] for row in rows])
    runs = []
    for seed, kernel in kernels.items():
        slot, direct = (fits[seed, method] for method in ("perStage", "directPerStage"))
        joint = readout_params("joint", slot, stats)
        grouped = readout_params("joint", slot, grouped_stats)
        direct_grouped = readout_params("joint", direct, grouped_stats)
        options = {
            "joint": (joint, kernel, 1),
            "collapseOnly": (joint, kernel, weight),
            "grouped": (grouped, kernel, weight),
            "likelihood": (likelihood_parameters(grouped, estimates), kernel, weight),
            "directLikelihood": (likelihood_parameters(direct_grouped, estimates), 1, weight),
        }
        run = {"seed": seed}
        for name, ((first, transition, last), scale, current_weight) in options.items():
            p = {key: probabilities(first, transition, signals["old"] * scale, signals[key] * scale * current_weight,
                                    late_strength=last)[:, 3, 1] for key in ("clean", "dirty", "restored")}
            run[name] = {**{key: (2 * (value - target).square()).mean().item() for key, value in p.items()},
                         "repairError": (p["clean"] - p["restored"]).abs().max().item()}
        runs.append(run)
    medians = {name: median(run[name]["clean"] for run in runs) for name in options}
    return {"calibration": support_meta, "evaluation": test_meta, "fit": estimates, "runs": runs, "medianBrier": medians,
            "crossContextCount": cross_counts}


def evaluate():
    started = monotonic()
    verify_pattern_law()
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    previous = json.loads((RESEARCH / "results/rtm-autoresearch-111.json").read_text())
    fits = {(row["seed"], row["method"]): row for row in archive["fits"]}
    kernels = {seed: -signals["clean"][0] for seed, signals in role_signals(slot_fixture()).items()}
    replay = evaluate_condition(PREVIOUS_DOMAIN, CONDITIONS[2], fits, kernels)
    source = previous["conditions"]["reversedMixed"]
    assert source["calibration"] == replay["calibration"] and source["evaluation"] == replay["evaluation"]
    scores = replay["medianBrier"]
    assert all(abs(scores[name] - source["medianBrier"][name]) <= 1e-9 for name in ("joint", "collapseOnly", "grouped"))
    primary = (*CONDITIONS[:3], HETEROGENEOUS)
    fresh = [{condition[0]: evaluate_condition(f"{DOMAIN}/{fold}", condition, fits, kernels)
              for condition in primary} for fold in range(4)]
    stress = {condition[0]: evaluate_condition(f"{DOMAIN}/0", condition, fits, kernels) for condition in CONDITIONS[3:]}
    all_primary = [row["medianBrier"] for fold in fresh for row in fold.values()]
    all_cases = [replay, *(row for fold in fresh for row in fold.values()), *stress.values()]
    shifted_gains = {split: median(fold[split]["medianBrier"]["collapseOnly"] - fold[split]["medianBrier"]["likelihood"]
                                   for fold in fresh) for split in ("reversedMixed", "heterogeneous")}
    gates = {
        "passesReplay": scores["grouped"] - scores["likelihood"] >= 0.05 and scores["collapseOnly"] - scores["likelihood"] >= 0.02,
        "passesShift": all(gain >= 0.02 for gain in shifted_gains.values()),
        "passesRobustness": all(row["likelihood"] - row["grouped"] <= 0.025 for row in all_primary),
        "passesDirect": all(row["likelihood"] - row["directLikelihood"] <= 0.02 for row in all_primary),
        "passesRepair": all(run["likelihood"]["repairError"] <= 1e-6 for case in all_cases for run in case["runs"]),
    }
    assert monotonic() - started <= 120
    return {"run": "112", "keepLikelihood": all(gates.values()), **gates,
            "shiftMedianGains": shifted_gains, "replay": replay, "fresh": fresh, "stress": stress}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(evaluate(), parser.parse_args().verify)
