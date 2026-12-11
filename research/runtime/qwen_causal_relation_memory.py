import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import signal
import sys
from time import monotonic

import torch

from archive_triple_forecast import canonical
from causal_relation_memory import CausalRelationMemory
from causal_tool_validation import TOOLS as REAL_TOOLS, worlds as validation_worlds
from learned_relation_proposals import LIMIT, TOOLS, observe, restored, table
from qwen35_checkpoint import MODEL, REVISION
from qwen_joint_pair import parent_record
from qwen_joint_pair_cue import frozen_readout
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CALIBRATION, QUESTIONS, addressed, fit_coefficients
from qwen_joint_triple_transfer import RESULTS
from structured_causal_discovery import OPS


CAP = 420
PHASES = ("first", "changed", "restored", "repaired")
QUERIES = tuple(product((0, 1), repeat=7))
MODEL_ARTIFACTS = RESULTS.parent / "models"


def exercise(memory, observer, replacement, blocked):
    withheld = [memory.read() is None]
    blocked_checks = memory.confirm(observer, blocked, LIMIT)
    blocked_ok = not blocked_checks and memory.read() is None
    checks, states = {}, {}
    for name, read in (("first", observer), ("changed", replacement), ("restored", observer)):
        if name != "first":
            memory.retract()
            withheld.append(memory.read() is None)
        checks[name] = memory.confirm(read, range(7), LIMIT)
        states[name] = memory.read()
    last = checks["restored"][-1] if checks["restored"] else None
    if last:
        _, _, fields, result = last
        memory.record(fields, 1 - result)
        dirty = memory.read()
        memory.record(fields, observer(fields))
    else:
        dirty = None
    states["repaired"] = memory.read()
    return states, {
        "beforeEvidence": withheld[0], "withdrawals": withheld[1:], "blocked": blocked_ok, "checks": checks,
        "dirty": None if dirty is None else dirty.rule, "reread": last is not None, "journal": memory.journal,
    }


def checksum_worlds():
    for tool, op, permutation in product(TOOLS, (*OPS, "parity3"), range(4)):
        name = f"{tool}/{op}/{permutation}"
        observed, truths, blocked = table(7, 2 + permutation % 3, op, Random(f"rtm/183/held/{name}"),
                                          lambda rule, bits: observe(tool, rule, bits))
        yield name, tool, op, observed, truths, blocked, lambda rule, bits, tool=tool: observe(tool, rule, bits)


def corpus(propose, worlds):
    audits, cases = {}, []
    unknown = 0
    for name, tool, op, observed, truths, blocked, reader in worlds:
        memory = CausalRelationMemory(observed, propose)
        first, changed = truths[0], truths[-1]

        def original(bits):
            return reader(first, bits)

        def replacement(bits):
            return reader(changed, bits)

        if op == "parity3":
            checks = memory.confirm(original, range(7), LIMIT)
            unknown += not checks and memory.read() is None
            audits[name] = {"unknown": True, "checks": checks, "proposals": memory.proposals}
            continue
        states, audits[name] = exercise(memory, original, replacement, blocked)
        replay = CausalRelationMemory(observed, propose)
        for event in memory.journal:
            replay.apply(*event)
        trace = audits[name]
        trace["replayed"] = replay.read() == states["repaired"]
        trace["expected"] = [first, changed, first]
        trace["selected"] = {phase: None if state is None else state.rule for phase, state in states.items()}
        trace["restoredRow"] = states["first"] is not None and states["first"] == states["restored"] == states["repaired"]
        trace["budget"] = max(map(len, trace["checks"].values()))
        points = {phase: [None if state is None else state.point(bits) for bits in QUERIES]
                  for phase, state in states.items()}
        results = {"first": [original(bits) for bits in QUERIES], "changed": [replacement(bits) for bits in QUERIES]}
        cases.append((tool, points, results))
    return cases, audits, unknown


def plan(cases):
    return {phase: sorted({point for _, views, _ in cases for point in views[phase] if point is not None})
            for phase in PHASES}


def measure(checkpoint, weights, points):
    def evaluate(read, _started):
        reports = []
        for question in QUESTIONS:
            calibration = [read([addressed(b, p) for p in CALIBRATION for b in (0, 1)],
                                question.replace("{a}", str(a))) for a in (0, 1)]
            phases = {}
            for phase, addresses in points.items():
                phases[phase] = []
                for a in (0, 1):
                    planned = [(b, p) for left, b, p in addresses if left == a]
                    if planned:
                        odds = read([addressed(b, p) for b, p in planned], question.replace("{a}", str(a)))
                        phases[phase].extend((a, b, p, value) for (b, p), value in zip(planned, odds, strict=True))
            reports.append({"calibration": calibration, "phases": phases})
        return reports

    return frozen_readout(checkpoint, weights, torch.device("cpu"), CAP, evaluate)


def mean_brier(probabilities, outcomes):
    return sum((p - y) ** 2 for p, y in zip(probabilities, outcomes, strict=True)) / len(outcomes)


def score(record, cases, audits, unknown, tools, expected_episodes, expected_unknown, calibration):
    structural = [trace for trace in audits.values() if "expected" in trace]
    confirmations = sum(trace["selected"][phase] == expected for trace in structural
                        for phase, expected in zip(PHASES[:3], trace["expected"], strict=True))
    summaries = {"confirmations": confirmations, "initialAbstentions": sum(trace["beforeEvidence"] for trace in structural),
                 "withdrawals": sum(sum(trace["withdrawals"]) for trace in structural),
                 "blocked": sum(trace["blocked"] for trace in structural), "unknown": unknown,
                 "restoredRows": sum(trace["reread"] and trace["restoredRow"] and trace["replayed"] for trace in structural),
                 "maxChecks": max(trace["budget"] for trace in structural)}
    groups = []
    for question, report, frozen in zip(QUESTIONS, record["reports"], calibration, strict=True):
        _, anchors, slopes = fit_coefficients({"oddsByLeft": frozen["calibration"]}, CALIBRATION)
        prediction = {}
        for phase, entries in report["phases"].items():
            prediction[phase] = {(a, b, p): probability(odds, anchors[a][b], slopes[a][b])
                                 for a, b, p, odds in entries}
        for tool in tools:
            risks = {"model": [], "neutral": [], "direct": [], "changed": [], "stale": []}
            restore_error = 0.0
            for source, points, results in cases:
                if source != tool:
                    continue
                values = {phase: [prediction[phase][point] if point is not None else 0.5 for point in points[phase]]
                          for phase in PHASES}
                for phase, actual in results.items():
                    risks["model"].append(mean_brier(values[phase], actual))
                    risks["neutral"].append(mean_brier([0.5] * len(actual), actual))
                    risks["direct"].append(mean_brier([0.5 if point is None else point[-1] for point in points[phase]], actual))
                risks["changed"].append(mean_brier(values["changed"], results["changed"]))
                risks["stale"].append(mean_brier(values["first"], results["changed"]))
                restore_error = max(restore_error, *(abs(a - b) for phase in ("restored", "repaired")
                                                     for a, b in zip(values["first"], values[phase], strict=True)))
            mean = {name: sum(items) / len(items) for name, items in risks.items()}
            groups.append({"tool": tool, "question": question, "brier": mean, "restoreError": restore_error,
                           "keep": mean["neutral"] - mean["model"] >= 0.10 and mean["stale"] - mean["changed"] >= 0.10
                           and mean["model"] - mean["direct"] <= 0.015 and restore_error <= 1e-6})
    expected = {"confirmations": 3 * expected_episodes, "initialAbstentions": expected_episodes,
                "withdrawals": 2 * expected_episodes, "blocked": expected_episodes, "unknown": expected_unknown,
                "restoredRows": expected_episodes}
    raw = [[tool, points, results] for tool, points, results in cases]
    return {"summary": summaries, "groups": groups, "evidenceDigest": sha256(canonical(raw)).hexdigest(),
            "audits": audits, "keep": all(summaries[key] == value for key, value in expected.items())
            and summaries["maxChecks"] <= LIMIT and all(group["keep"] for group in groups)}


def main():
    parser = argparse.ArgumentParser()
    control = parser.add_mutually_exclusive_group(required=True)
    control.add_argument("--checkpoint", type=Path)
    control.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--real-tools", action="store_true")
    args = parser.parse_args()
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(1)
    fixture = sys.stdin.buffer.read()
    assert json.loads(fixture)["schema"] == "rtm/m4-pair-lm-fixture/1"
    parent, binding, parent_digest = parent_record(sha256(fixture).hexdigest())
    reference = parent["stages"][1]["data"]["weights"]
    proposal_bytes = (RESULTS / "rtm-autoresearch-182.json").read_bytes()
    proposals = json.loads(proposal_bytes)
    assert proposals["run"] == "182" and proposals["scores"]["keep"]
    proposer = restored(proposals["weights"]["learned"]).propose
    assert CausalRelationMemory((), proposer).read() is None
    cohort = validation_worlds() if args.real_tools else checksum_worlds()
    cases, audits, unknown = corpus(proposer, cohort)
    points = plan(cases)
    identity = {"run": "185" if args.real_tools else "183", "parentDigest": parent_digest, "weightsDigest": reference["sha256"],
                "proposalDigest": sha256(proposal_bytes).hexdigest()}
    if args.real_tools:
        calibration_bytes = (RESULTS / "rtm-autoresearch-183.json").read_bytes()
        baseline = json.loads(calibration_bytes)
        assert baseline["run"] == "183" and baseline["scores"]["keep"]
        assert baseline["weightsDigest"] == identity["weightsDigest"] and baseline["proposalDigest"] == identity["proposalDigest"]
        identity["calibration183Digest"] = sha256(calibration_bytes).hexdigest()
    directory = args.parent_receipts if args.parent_receipts else MODEL_ARTIFACTS
    if args.parent_receipts:
        assert read_receipts(directory, binding) == parent["stages"]
    weights = load_weights(directory, reference)
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        record = {**identity, **measure(args.checkpoint, weights, points), "wallSeconds": monotonic() - started}
    assert all(record[key] == value for key, value in identity.items())
    assert (record["model"], record["revision"], record["precision"]) == (MODEL, REVISION, "float32")
    assert 0 < record["seconds"] <= record["wallSeconds"] <= CAP
    for report in record["reports"]:
        assert report["phases"].keys() == points.keys()
        assert all([tuple(row[:3]) for row in report["phases"][phase]] == targets for phase, targets in points.items())
    if args.real_tools:
        scores = score(record, cases, audits, unknown, REAL_TOOLS, 12, 0, baseline["reports"])
    else:
        scores = score(record, cases, audits, unknown, TOOLS, 24, 8, record["reports"])
    if args.verify:
        assert json.loads(canonical(scores)) == record["scores"]
    else:
        print(canonical({**record, "scores": scores}).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
