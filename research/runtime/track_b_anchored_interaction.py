import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from track_b_moment_initialization import NEW_WORLDS as WORLDS_101
from track_b_moment_initialization import cohort, moment_initial, role_signals, score_completed, summary
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import initial, probabilities, verify_or_print


ARMS = ("moment", "anchored")
NEW_WORLDS = ((2, (1, 2, 2)), (0, (3, 2, 1)), (3, (2, 1, 3)), (1, (2, 3, 2)))


def gradient_probe(start, signal, counts, seen):
    def gradient(interaction):
        neutral = torch.zeros_like(start)
        neutral[:4] = start[:4]
        neutral[7] = interaction
        neutral.requires_grad_()
        p = probabilities(neutral, signal, "queryTable")[:, seen]
        nll = -(counts * p.log()).sum() / 3072
        value, = torch.autograd.grad(nll, neutral)
        return value[8:][seen]

    plain, anchor = gradient(0), gradient(1)
    channel_product = (signal * start[:4].reshape(2, 2)).sum(dim=2).prod(dim=1)
    contrast = counts[..., 0] - counts[..., 1]
    slope = 0.99 / (4 * (0.99 * 0.5 + 0.00485))
    expected = (channel_product @ contrast) * (slope / 3072)
    assert plain.abs().max() == 0 and torch.allclose(anchor, expected, atol=1e-12, rtol=0)
    return {"unanchored": plain.tolist(), "anchored": anchor.tolist()}


def evaluate(seed, signals, counts, held, laws):
    seen = [q for q in range(4) if q != held]
    counts = counts[:, seen]
    assert counts.shape == (16, 3, 2) and counts.sum() == 3072
    start, _ = moment_initial(initial(seed), signals["clean"], counts, seen)
    probe = gradient_probe(start, signals["clean"], counts, seen)
    results = {arm: score_completed(start, signals, counts, seen, held, laws, anchor_interaction=(arm == "anchored"))
               for arm in ARMS}
    return {"seed": seed, "gradientProbe": probe, **results}


def experiment():
    started = monotonic()
    signals = role_signals(slot_fixture())
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-101.json").read_text())
    previous = cohort(signals, "101", WORLDS_101, "rtm/two-mode/101/data", evaluate)
    fresh = cohort(signals, "102", NEW_WORLDS, "rtm/two-mode/102/data", evaluate)
    deltas = []
    for world, expected_world in zip(previous, archive["freshWorlds"], strict=True):
        assert world["trainDigest"] == expected_world["trainDigest"]
        for run, expected in zip(world["runs"], expected_world["runs"], strict=True):
            assert run["seed"] == expected["seed"]
            for base, candidate, archived in zip(run["moment"]["scores"], run["anchored"]["scores"],
                                                 expected["moment"]["scores"], strict=True):
                assert abs(base["clean"] - archived["clean"]) <= 1e-8
                deltas.append((base["clean"], candidate["clean"]))
    assert sum(before > 0.5 for before, _ in deltas) == 6
    old_gate = all(after - before <= (-0.015 if before > 0.5 else 0.02) for before, after in deltas)
    old_summary, fresh_summary = summary(previous, ARMS), summary(fresh, ARMS)
    candidate, baseline = fresh_summary["anchored"], fresh_summary["moment"]
    fresh_gate = (candidate["max"] <= 0.5 and
                  all(a - b <= 0.02 for a, b in zip(candidate["medians"], baseline["medians"], strict=True)))
    repaired = all(max(run[arm]["correction"].values()) <= 1e-6 for world in previous + fresh for run in world["runs"] for arm in ARMS)
    assert monotonic() - started <= 120
    return {"run": "102", "keepAnchored": old_gate and fresh_gate and repaired, "passesPrevious": old_gate,
            "passesFresh": fresh_gate, "passesCorrection": repaired, "previousSummary": old_summary,
            "freshSummary": fresh_summary, "previousWorlds": previous, "freshWorlds": fresh}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
