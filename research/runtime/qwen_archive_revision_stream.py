import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from archive_triple_forecast import HISTORY, TOOLS, archive, canonical, collect, conditional, inspect
from qwen_archive_fp32_correction import measure
from qwen_gb10_addressed_precision import CAP
from qwen_joint_pair import parent_record
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CONTEXTS, POINTS, QUESTIONS, fit_coefficients
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


def replay(evidence):
    cases, calls = [], 0
    digest = sha256()
    for tool in TOOLS:
        history, history_calls = collect(tool, "history", HISTORY, digest)
        restored = [(i, inspect(tool, archive(tool, "history", i), 2)) for i in range(0, HISTORY, 16)]
        assert all(history[i][2] == outcome for i, outcome in restored)
        digest.update(bytes(outcome for _, outcome in restored))
        cases.append({"tool": tool, "observations": history, "corrections": restored})
        calls += history_calls + len(restored)
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-archive-triple-revision.mjs"
    raw = subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script), "--trace"],
                                  input=canonical(cases), timeout=10)
    runs = json.loads(raw)
    for run, old in zip(runs, evidence["groups"], strict=True):
        assert all(run[key] == old[key] for key in ("tool", "baseline", "dirty", "restored", "checkedEdits"))
        assert len(run["trace"]) == 32 and run["trace"][15]["counts"] == run["dirty"]
        assert run["trace"][-1]["counts"] == run["restored"]
        assert [entry["index"] for entry in run["trace"]] == list(range(0, HISTORY, 16)) * 2
    assert calls == 1568
    return runs, {"historicalReadDigest": digest.hexdigest(), "traceDigest": sha256(raw).hexdigest(), "physicalCalls": calls}


def inputs_for(runs):
    inputs = {}
    for run in runs:
        for step, counts in enumerate([run["baseline"], *(row["counts"] for row in run["trace"])]):
            p = conditional([count + 0.5 for count in counts])
            inputs[f"{run['tool']}/{step}"] = [[(0, p[2 * a]), (1, p[2 * a + 1])] for a in (0, 1)]
    return inputs


def assess(record, runs, calibration, inputs):
    odds = record["odds"]
    assert odds.keys() == inputs.keys()
    conditions = []
    for index, (wording, report) in enumerate(zip(QUESTIONS, calibration, strict=True)):
        _, anchors, slopes = fit_coefficients(report, POINTS)
        for run in runs:
            rates, values = [], []
            tool = run["tool"]
            for step in range(len(run["trace"]) + 1):
                key = f"{tool}/{step}"
                by_left = odds[key][index]["oddsByLeft"]
                assert len(by_left) == 2 and all(len(row) == 2 and all(isfinite(x) for x in row) for row in by_left)
                values.append([probability(by_left[a][b], anchors[a][b], slopes[a][b]) for a, b in CONTEXTS])
                rates.append([inputs[key][a][b][1] for a, b in CONTEXTS])
            edits, unaffected = [], []
            for step, (p, q, read_p, read_q) in enumerate(zip(rates[:-1], rates[1:], values[:-1], values[1:], strict=True), 1):
                changed = [i for i, (before, after) in enumerate(zip(p, q, strict=True)) if before != after]
                assert len(changed) == 1
                row = changed[0]
                direction = 1 if q[row] > p[row] else -1
                edits.append({"step": step, "archiveIndex": run["trace"][step - 1]["index"], "context": list(CONTEXTS[row]),
                              "directDelta": q[row] - p[row], "modelDelta": read_q[row] - read_p[row],
                              "signedChange": direction * (read_q[row] - read_p[row])})
                unaffected.extend(abs(read_q[i] - read_p[i]) for i in range(len(CONTEXTS)) if i != row)
            assert rates[0] == rates[-1]
            final_error = max(abs(p - q) for p, q in zip(values[0], values[-1], strict=True))
            stable_error = max(unaffected)
            floor = min(item["signedChange"] for item in edits)
            conditions.append({"tool": tool, "wording": wording, "edits": edits, "unchangedCount": len(unaffected),
                               "minSignedChange": floor, "maxUnchangedError": stable_error, "restoreError": final_error,
                               "keep": floor >= 0.0001 and max(stable_error, final_error) <= 1e-6})
    changed = sum(len(condition["edits"]) for condition in conditions)
    unaffected = sum(condition["unchangedCount"] for condition in conditions)
    assert changed == 128 and unaffected == 384
    return {"conditions": conditions, "changedComparisons": changed, "unchangedComparisons": unaffected,
            "keep": all(condition["keep"] for condition in conditions)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    reference = parent["stages"][1]["data"]["weights"]
    artifacts = {i: (RESULTS / f"rtm-autoresearch-{i}.json").read_bytes() for i in (157, 168, 170)}
    calibration, archive_result, fp32 = (json.loads(data) for data in artifacts.values())
    assert fp32["run"] == "170" and fp32["precision"] == "float32" and fp32["scores"]["keep"]
    assert fp32["archive168Digest"] == sha256(artifacts[168]).hexdigest()
    assert fp32["calibration157Digest"] == sha256(artifacts[157]).hexdigest()
    assert (fp32["fixtureDigest"], fp32["parentDigest"], fp32["weightsDigest"]) == (digest, parent_digest, reference["sha256"])
    runs, trace = replay(archive_result)
    inputs = inputs_for(runs)
    fields = ("model", "revision", "files", "cuda", "pytorch", "gpu", "transformers", "precision", "device",
              "fixtureDigest", "parentDigest", "weightsDigest", "archive168Digest", "calibration157Digest")
    identity = {"run": "174", **{key: fp32[key] for key in fields}, **trace,
                "baseline170Digest": sha256(artifacts[170]).hexdigest()}
    if args.checkpoint:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        weights = load_weights(args.parent_receipts, reference)
        started = monotonic()
        record = {**identity, **measure(args.checkpoint, weights, inputs)}
        assert monotonic() - started <= CAP
    else:
        record = json.loads(args.verify.read_bytes())
    assert all(record[key] == value for key, value in identity.items())
    assert 0 < record["inferenceSeconds"] < record["seconds"] <= CAP
    assert 0 < record["peakAllocatedBytes"] <= record["peakReservedBytes"]
    verify_or_print({**record, "scores": assess(record, runs, calibration["reports"], inputs)}, args.verify)


if __name__ == "__main__":
    main()
