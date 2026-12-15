"""Independently replay stored native results, signatures, and sealed forecasts."""

import argparse
import gzip
import json
from collections import defaultdict
from math import isclose
from pathlib import Path

import torch

import rtm_signed_route_transfer as trial
from rtm_learned_source_acquisition import seal
from rtm_service.adaptive_measurement import accept_challenge, next_challenge
from rtm_signed_route_memory import predictions, verify_correction


def read_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def sealed_rows(blocks):
    return [[{k: v for k, v in row.items() if k not in ("outcomes", "correction")} for row in rows] for rows in blocks]


def audit(archive, weights, checkpoint):
    torch.set_num_threads(4)
    readouts, model, training = predictions(weights, checkpoint, threads=4)
    oracle, bound = trial.score_oracle()
    readouts["oracle"] = oracle
    record = read_record(archive)
    assert record["training"] == training and record["populationOracleBrier"] == bound
    blocks = record["blocks"]
    assert len(blocks) == record["independentSites"] == len(trial.SITES)
    evidence = [[{k: v for k, v in row.items() if k not in ("forecast", "correction")} for row in rows] for rows in blocks]
    assert seal(sealed_rows(blocks)) == record["forecastSeal"] and seal(evidence) == record["evidenceSeal"]
    counts = dict.fromkeys(("openapi", "mcp"), 0)
    max_difference = 0.0
    for site, rows in enumerate(blocks):
        assert len(rows) == len(trial.TOOLS)
        for family, row in enumerate(rows):
            episode = site * len(trial.TOOLS) + family
            assert row["episode"] == episode and row["family"] == trial.TOOLS[family]
            transport = ("openapi", "mcp")[(site + family) % 2]
            assert row["transport"] == transport
            public = trial.signer(transport).public_key().public_bytes_raw().hex()
            pair = row["evidence"]["adaptive"]
            archived = iter([*row["old"], pair["witness"], pair["challenge"], *row["evidence"]["fixed"],
                             *row["evidence"]["alwaysCommon"], *row["outcomes"], row["correction"]["replay"]])

            def call(body):
                expected = next(archived)
                counts[transport] += 1
                answer = trial.resolve(transport, **body)
                assert {**answer, "point": 0} == expected
                return answer

            old = [trial.observe_validation(call, episode, public, point, 1) for point in range(4)]
            restored, direct = trial.acquire(call, episode, public)
            reference = row["evidence"].copy()
            reference["key"] = tuple(reference["key"])
            assert restored == reference
            key = restored["key"]
            direct.update({name: table[key] for name, table in readouts.items()})
            for name, probability in direct.items():
                output = trial.prior.predictions(probability, [item["receipt"]["outcome"] for item in old])
                error = max(abs(p - q) for p, q in zip(output, row["forecast"][name], strict=True))
                max_difference = max(max_difference, error)
                assert error <= 2e-5
            for point in range(4):
                trial.observe_validation(call, episode, public, point, 2)
            scope = f"native-{episode}"
            root = trial.commitment(trial.NAMESPACE, "adaptive", episode)
            spec = trial.adaptive_plan(episode, public, root)["plan"]["adaptive_route"]
            action, identity, binding = next_challenge(spec, root, pair["witness"], 0, trial.VERSION, scope, public)
            replay = trial.read(call, trial.preview(episode, action), binding, 3)
            accept_challenge(replay, 0, trial.VERSION, scope, public, identity, binding)
            corrected = trial.stage_value(replay, episode, action, "challenge")
            assert verify_correction(model, key, corrected) == row["correction"]["changed"]
    assert counts == record["calls"] and trial.summarize(blocks) == record["summary"]
    return {"auditedSites": len(blocks), "nativeCallsReplayed": counts, "maxProbabilityDelta": max_difference,
            "evidenceSeal": record["evidenceSeal"]}


def prediction_key(row):
    observed = [result["receipt"]["outcome"] for result in row["old"]]
    return "".join(map(str, (*row["evidence"]["key"], *observed)))


def reconstruct_forecasts(blocks, patches):
    return [[{**row, "forecast": {**row["forecast"], **patches[prediction_key(row)]}} for row in block] for block in blocks]


def same_summary(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_summary(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same_summary(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float):
        return isclose(left, right, rel_tol=0, abs_tol=1e-12)
    return left == right


def compare(mac, gb10):
    primary, secondary = read_record(mac), read_record(gb10)
    for key in ("run", "release", "training", "populationOracleBrier", "calls", "evidenceSeal", "independentSites"):
        assert primary[key] == secondary[key]
    forecast_patches = {}
    maximum_delta = defaultdict(float)
    for left, right in zip(primary["blocks"], secondary["blocks"], strict=True):
        for row, other in zip(left, right, strict=True):
            assert {k: v for k, v in row.items() if k != "forecast"} == {k: v for k, v in other.items() if k != "forecast"}
            key = prediction_key(row)
            patch = {}
            for name, values in row["forecast"].items():
                values2 = other["forecast"][name]
                difference = max(abs(p - q) for p, q in zip(values, values2, strict=True))
                maximum_delta[name] = max(maximum_delta[name], difference)
                if difference:
                    patch[name] = values2
            assert forecast_patches.setdefault(key, patch) == patch
    assert max(maximum_delta.values()) <= 2e-5
    reconstructed = reconstruct_forecasts(primary["blocks"], forecast_patches)
    assert seal(sealed_rows(reconstructed)) == secondary["forecastSeal"]
    return {"run": primary["run"], "release": primary["release"], "independentSites": primary["independentSites"],
            "calls": primary["calls"], "evidenceSeal": primary["evidenceSeal"],
            "macForecastSeal": primary["forecastSeal"], "gb10ForecastSeal": secondary["forecastSeal"],
            "maximumProbabilityDelta": dict(maximum_delta), "gb10ForecastPatches": forecast_patches,
            "gb10Summary": secondary["summary"]}


def verify_comparison(mac, comparison):
    primary = read_record(mac)
    compact = json.loads(comparison.read_text())
    for key in ("run", "release", "independentSites", "calls", "evidenceSeal"):
        assert primary[key] == compact[key]
    assert seal(sealed_rows(primary["blocks"])) == compact["macForecastSeal"]
    reconstructed = reconstruct_forecasts(primary["blocks"], compact["gb10ForecastPatches"])
    assert seal(sealed_rows(reconstructed)) == compact["gb10ForecastSeal"]
    assert same_summary(trial.summarize(reconstructed), compact["gb10Summary"])
    return {"verifiedGb10ForecastSeal": compact["gb10ForecastSeal"], "independentSites": compact["independentSites"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("MAC", "GB10"))
    mode.add_argument("--verify-comparison", nargs=2, type=Path, metavar=("MAC", "SUMMARY"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.compare is not None:
        result = compare(*args.compare)
    elif args.verify_comparison is not None:
        result = verify_comparison(*args.verify_comparison)
    else:
        if args.weights is None or args.checkpoint is None:
            parser.error("--archive requires --weights and --checkpoint")
        result = audit(args.archive, args.weights, args.checkpoint)
    print(json.dumps(result, indent=2, sort_keys=True))
