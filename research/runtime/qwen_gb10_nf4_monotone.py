import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from time import monotonic

from qwen_gb10_nf4_control import PRECISIONS
from qwen_joint_pair_oracle import monotone_floor
from qwen_joint_triple_monotone import interpolate, monotone_curve
from qwen_joint_triple_readout import CALIBRATION, CONTEXTS, QUESTIONS, STATES
from qwen_joint_triple_text_control import point_sets
from qwen_joint_triple_transfer import RESULTS, TOOLS, observe
from two_mode_factorized import verify_or_print


def evaluate(report, points, physical):
    tables = [dict(zip(keys, (odds for odds, _ in observations), strict=True))
              for keys, observations in zip(points, report, strict=True)]
    assert len(physical) == 2 and physical[0]["support"] == physical[1]["support"]
    weights = physical[0]["support"]
    total = sum(weights)
    risks, floors, repairs = [], [], []
    ties = inversions = 0
    for index, (a, b) in enumerate(CONTEXTS):
        curve = monotone_curve([tables[a][b, p] for p in CALIBRATION], CALIBRATION)
        targets, scores = [], []
        for row in physical:
            distribution = [row[state]["forecast"][index] for state in STATES]
            odds = [tables[a][b, p] for p in distribution]
            clean, _, repaired = [interpolate(curve, value) for value in odds]
            risks.append(weights[index] / total * (distribution[0] - clean)**2)
            repairs.append(abs(clean - repaired))
            targets.append(distribution[0])
            scores.append(odds[0])
        assert targets[0] != targets[1]
        ties += scores[0] == scores[1]
        inversions += (scores[0] - scores[1]) * (targets[0] - targets[1]) < 0
        floors.append(weights[index] / total * monotone_floor(scores, targets))
    return {"excessBrier": fsum(risks), "restoreError": max(repairs), "oracleFloor": fsum(floors),
            "ties": ties, "inversions": inversions}


def replay():
    started = monotonic()
    raw = (RESULTS / "rtm-autoresearch-165.json").read_bytes()
    archive = json.loads(raw)
    evidence = observe()
    assert [arm["precision"] for arm in archive["arms"]] == list(PRECISIONS)
    assert all(arm["run"] == "165" and arm["evidenceDigest"] == evidence["evidenceDigest"] for arm in archive["arms"])
    _, points, _ = point_sets(evidence)
    groups = []
    bf16, nf4 = [arm["reports"] for arm in archive["arms"]]
    for question, bf16_report, nf4_report in zip(QUESTIONS, bf16, nf4, strict=True):
        for tool in TOOLS:
            physical = [row for row in evidence["rows"] if row["tool"] == tool]
            base = evaluate(bf16_report, points, physical)
            quantized = evaluate(nf4_report, points, physical)
            difference = quantized["excessBrier"] - base["excessBrier"]
            groups.append({"wording": question, "tool": tool, "bf16": base, "nf4": quantized,
                           "nf4BrierDifference": difference,
                           "qualityPass": difference <= 0.005 and max(base["restoreError"], quantized["restoreError"]) <= 1e-6,
                           "nf4OracleFloorExceedsGate": quantized["oracleFloor"] > base["excessBrier"] + 0.005})
    saving = archive["scores"]["peakAllocationSaving"]
    assert monotonic() - started <= 30
    return {"run": "166", "source165Sha256": sha256(raw).hexdigest(), "groups": groups,
            "peakAllocationSaving": saving, "keep": len(groups) == 4 and saving >= 0.15 and all(g["qualityPass"] for g in groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(replay(), parser.parse_args().verify)
