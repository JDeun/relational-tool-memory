import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from track_b_hidden_stage_revision import probabilities
from track_b_moment_initialization import role_signals
from track_b_paired_hazard_calibration import readout_params
from track_b_pattern_likelihood import fit_support, likelihood_parameters
from track_b_probe_provenance import CONDITIONS, DOMAIN as PREVIOUS_DOMAIN, episodes
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/113"
SHARED_REVERSED = ("sharedReversed", (13, 1), (5, 5), 0, False)
PRIMARY = (CONDITIONS[0], CONDITIONS[2], SHARED_REVERSED)


def verify_control_moments():
    for h, r, s in ((Fraction(1, 4), Fraction(1, 8), Fraction(1, 4)),
                    (Fraction(1, 2), Fraction(1, 8), Fraction(1, 8)),
                    (Fraction(13, 16), Fraction(1, 16), Fraction(5, 16))):
        for shared in (False, True):
            mass = within = across = failed = Fraction(0)
            for old, drawn, reset, e0, e1, e2, econtrol in product((0, 1), repeat=7):
                if shared and econtrol != e2:
                    continue
                weight = Fraction(1, 4) * (h if reset else 1 - h)
                weight *= (r if e0 else 1 - r) * (r if e1 else 1 - r) * (s if e2 else 1 - s)
                if not shared:
                    weight *= s if econtrol else 1 - s
                current = drawn if reset else old
                a, b, c = (2 * bit - 1 for bit in (old ^ e0, old ^ e1, current ^ e2))
                mass += weight
                within += weight * a * b
                across += weight * Fraction((a + b) * c, 2)
                failed += weight * econtrol
            assert mass == 1
            assert within == (1 - 2 * r) ** 2
            assert across == (1 - h) * (1 - 2 * r) * (1 - 2 * s)
            assert failed == s
            assert 1 - across / ((1 - 2 * r) * (1 - 2 * failed)) == h


def control_stats(rows, passive=None):
    assert all(row.keys() == {"old", "clean", "controlFailed"} for row in rows)
    states = ("old", "clean")
    old, new = (torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in states)
    observed = new != 0
    if passive is not None:
        passive_old, passive_new = (torch.tensor([row[key] for row in passive], dtype=torch.float64) for key in states)
        assert torch.equal(old, passive_old) and torch.equal(new[observed], passive_new[observed])
    assert (observed.sum(dim=(1, 2)) == 1).all()
    failed = torch.tensor([row["controlFailed"] for row in rows], dtype=torch.float64)
    assert ((failed == 0) | (failed == 1)).all()
    counts, failures, within, across = [], [], [], []
    for stage in range(2):
        selected = observed[:, stage].any(dim=1)
        assert selected.any()
        a, b = old[selected, stage].T
        c, d = new[selected, stage].T
        counts.append(selected.sum().item())
        failures.append(int(failed[selected].sum()))
        within.append((-a * b).mean())
        across.append(((a - b) * (c - d)).mean() / 2)
    return counts, failures, torch.stack(within), torch.stack(across)


def control_params(fit, stats):
    counts, failures, within, across = stats
    previous_strength = torch.tensor(fit["strength"], dtype=torch.float64)
    previous_hazard = torch.tensor(fit["hazard"], dtype=torch.float64)
    p = (within.new_tensor(failures) + 0.5) / (within.new_tensor(counts) + 1)
    late = 1 - 2 * p.clamp(0.01, 0.49)
    early = within.clamp_min(0.06).sqrt().clamp(0.02, 0.98)
    strength = torch.where(within > 0.06, 2 * early.atanh(), previous_strength)
    retention = across / (within.clamp_min(0.06).sqrt() * late)
    hazard = torch.where((within > 0.06) & (late > 0.10), (1 - retention).clamp(0.01, 0.99), previous_hazard)
    return (strength, hazard, 2 * late.atanh()), (strength, previous_hazard, 2 * late.atanh())


def evaluate_condition(domain, condition, fits, kernels, check_noise=None):
    split, hazard, late, separate, cross_shared = condition
    options = {"domain": domain}
    passive, passive_meta, shared = episodes(f"{split}-cal", hazard, late, separate, cross_shared, support_only=True, **options)
    check, check_meta, check_shared = episodes(f"{split}-cal", hazard, late, separate, cross_shared, support_only=True,
                                               control_rates=late if check_noise is None else check_noise, **options)
    assert torch.equal(shared, check_shared)
    assert all(passive_meta[key]["calls"] == check_meta[key]["calls"] for key in passive_meta)
    stats, grouped_stats, estimates, cross_counts = fit_support(passive, shared)
    check_stats = control_stats(check, passive)
    rows, test_meta, shared = episodes(f"{split}-eval", hazard, late, separate, cross_shared, support_only=False, **options)
    assert all(row["query"] == 3 for row in rows)
    signals = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in ("old", "clean", "dirty", "restored")}
    weight = torch.where(shared[:, None, None], 0.5, 1)
    target = torch.tensor([row["target"] for row in rows])
    runs = []
    for seed, kernel in kernels.items():
        slot, direct = (fits[seed, name] for name in ("perStage", "directPerStage"))
        grouped = readout_params("joint", slot, grouped_stats)
        adapted, noise_only = control_params(slot, check_stats)
        methods = {
            "collapseOnly": (readout_params("joint", slot, stats), kernel),
            "grouped": (grouped, kernel),
            "likelihood": (likelihood_parameters(grouped, estimates), kernel),
            "noiseOnlyControl": (noise_only, kernel),
            "control": (adapted, kernel),
            "directControl": (control_params(direct, check_stats)[0], 1),
        }
        run = {"seed": seed}
        for name, ((first, transition, last), scale) in methods.items():
            p = {key: probabilities(first, transition, signals["old"] * scale, signals[key] * scale * weight,
                                    late_strength=last)[:, 3, 1] for key in ("clean", "dirty", "restored")}
            run[name] = {**{key: (2 * (value - target).square()).mean().item() for key, value in p.items()},
                         "hazard": transition.tolist(), "repairError": (p["clean"] - p["restored"]).abs().max().item()}
        runs.append(run)
    counts, failures, within, across = check_stats
    return {"passiveCalibration": passive_meta, "controlCalibration": check_meta, "evaluation": test_meta,
            "controlStats": {"count": counts, "failures": failures, "withinOld": within.tolist(), "acrossEpochs": across.tolist()},
            "crossContextCount": cross_counts, "runs": runs,
            "medianBrier": {name: median(run[name]["clean"] for run in runs) for name in methods}}


def evaluate():
    started = monotonic()
    verify_control_moments()
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    previous = json.loads((RESEARCH / "results/rtm-autoresearch-112.json").read_text())["replay"]
    fits = {(row["seed"], row["method"]): row for row in archive["fits"]}
    kernels = {seed: -signals["clean"][0] for seed, signals in role_signals(slot_fixture()).items()}
    replay = evaluate_condition(PREVIOUS_DOMAIN, CONDITIONS[2], fits, kernels)
    assert replay["passiveCalibration"] == previous["calibration"] and replay["evaluation"] == previous["evaluation"]
    scores = replay["medianBrier"]
    assert all(abs(scores[name] - previous["medianBrier"][name]) <= 1e-9 for name in ("collapseOnly", "grouped", "likelihood"))
    fresh = [{condition[0]: evaluate_condition(f"{DOMAIN}/{fold}", condition, fits, kernels)
              for condition in PRIMARY} for fold in range(4)]
    stress = evaluate_condition(f"{DOMAIN}/0", ("mismatched", *SHARED_REVERSED[1:]), fits, kernels, check_noise=(1, 2))
    all_primary = [row["medianBrier"] for fold in fresh for row in fold.values()]
    matched_reference = [fold[split]["medianBrier"] for fold in fresh for split in ("nominal", "reversedMixed")]
    shared = [fold["sharedReversed"]["medianBrier"] for fold in fresh]
    gains = {name: median(row[name] - row["control"] for row in shared) for name in ("likelihood", "noiseOnlyControl")}
    gates = {
        "passesReplay": scores["likelihood"] - scores["control"] >= 0.03 and scores["collapseOnly"] - scores["control"] >= 0.02,
        "passesShared": gains["likelihood"] >= 0.03 and gains["noiseOnlyControl"] >= 0.02,
        "passesRobustness": all(row["control"] - row["likelihood"] <= 0.025 for row in matched_reference),
        "passesDirect": all(row["control"] - row["directControl"] <= 0.02 for row in all_primary),
        "passesRepair": all(run["control"]["repairError"] <= 1e-6
                            for case in [replay, *(row for fold in fresh for row in fold.values()), stress] for run in case["runs"]),
    }
    assert monotonic() - started <= 120
    return {"run": "113", "keepControl": all(gates.values()), **gates,
            "sharedMedianGains": gains, "replay": replay, "fresh": fresh, "mismatched": stress}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(evaluate(), parser.parse_args().verify)
