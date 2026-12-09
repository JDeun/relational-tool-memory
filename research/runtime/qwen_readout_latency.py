import argparse
import json
import math
from pathlib import Path
import platform
import random
import signal
from statistics import median
from time import monotonic, perf_counter_ns

import torch

from qwen_channel_interaction import HELD, PROMPT, calibrated, episodes, fixture, phase
from qwen_physical_readout import fit_readouts, physical_metrics, physical_rows, text_prompt
from two_mode_factorized import verify_or_print


def compact_prompt(values):
    first, second, interaction = (int(x) for x in values)
    return f"Contrasts {first:+d},{second:+d}. Interaction {interaction:+d} (negative: success, positive: failure). {PROMPT}"


def request_timing(model, tokenizer, bridge, prefix, ids, phase_sign, contrasts, readouts):
    arms = ("adapter", "compact", "text", "direct")
    expected = {}
    for arm in arms:
        record = readouts[arm]
        odds = (phase_sign * contrasts.prod(dim=1)).tolist() if arm == "direct" else [row[0] for row in record["clean"]]
        expected[arm] = calibrated(odds, record["calibration"])[:, 1].tolist()

    def request(arm, pattern):
        first = (pattern & 1) - (pattern >> 1 & 1)
        second = (pattern >> 2 & 1) - (pattern >> 3 & 1)
        features = (phase_sign * first, phase_sign * second, phase_sign * first * second)
        if arm == "direct":
            odds = features[2]
        else:
            with torch.no_grad():
                if arm == "adapter":
                    vector = torch.zeros((1, 64))
                    vector[0, :3] = torch.tensor(features, dtype=torch.float32) * 4
                    logits = bridge.logits(model, prefix, vector)[0]
                else:
                    render = compact_prompt if arm == "compact" else text_prompt
                    tokens = tokenizer(render(features), add_special_tokens=False, return_tensors="pt").input_ids
                    logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
                odds = logits[ids[1]].item() - logits[ids[0]].item()
        mapping = readouts[arm]["calibration"]
        return 1 / (1 + math.exp(-(mapping["scale"] * odds + mapping["bias"])))

    for pattern in range(16):
        for arm in arms:
            assert abs(request(arm, pattern) - expected[arm][pattern]) <= 1e-4

    samples = {arm: [] for arm in arms}
    errors = dict.fromkeys(arms, 0.0)
    rng = random.Random(9805)
    for _ in range(3):
        for pattern in range(16):
            order = list(arms)
            rng.shuffle(order)
            for arm in order:
                started = perf_counter_ns()
                probability = request(arm, pattern)
                latency = perf_counter_ns() - started
                errors[arm] = max(errors[arm], abs(probability - expected[arm][pattern]))
                samples[arm].append(latency)
    assert max(errors.values()) <= 1e-4
    return {"samplesNs": samples, "maxProbabilityDelta": errors}


def run_model(train, calibration, contrasts, signs):
    from qwen_bridge import MODEL, REVISION, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(300)
    fit, readouts, bridge, prefix, ids = fit_readouts(model, tokenizer, train, calibration, contrasts, signs,
                                                      {"text": text_prompt, "compact": compact_prompt})
    timing = request_timing(model, tokenizer, bridge, prefix, ids, signs[HELD].item(), contrasts, readouts)
    assert monotonic() - started <= 300
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "platform": platform.platform(),
            "cpuThreads": torch.get_num_threads(), "adapterFit": fit, "readouts": readouts, "timing": timing}


def timing_summary(timing):
    samples = timing["samplesNs"]
    assert all(len(values) == 48 and min(values) > 0 for values in samples.values())
    latency = {arm: {"medianMs": median(values) / 1e6, "p95Ms": sorted(values)[45] / 1e6} for arm, values in samples.items()}
    reduction = 1 - median(a / b for a, b in zip(samples["adapter"], samples["compact"], strict=True))
    assert max(timing["maxProbabilityDelta"].values()) <= 1e-4
    return {"latency": latency, "pairedCompactReduction": reduction}


def summarize(cases, contrasts, signs, readouts, timing):
    compact = physical_metrics(cases, contrasts, signs, {**readouts, "text": readouts["compact"]}, bootstrap_seed=9801)
    original = physical_metrics(cases, contrasts, signs, readouts, bootstrap_seed=9801)
    results = []
    for small, large in zip(compact["tools"], original["tools"], strict=True):
        assert small["digest"] == large["digest"] and small["upperBrierDifference"]["direct"] == large["upperBrierDifference"]["direct"]
        shared = {key: small[key] for key in ("tool", "digest", "calls", "episodes", "noiseSixteenths")}
        results.append({**shared, "metrics": {**large["metrics"], "compact": small["metrics"]["text"]},
                        "upperBrierDifference": {**large["upperBrierDifference"], "compact": small["upperBrierDifference"]["text"]}})

    cost = timing_summary(timing)
    quality = all(row["upperBrierDifference"]["compact"] <= 0.02 and row["metrics"]["adapter"]["repairError"] <= 1e-6
                  for row in results)
    direct = all(row["upperBrierDifference"]["direct"] <= 0.02 for row in results)
    return {"keepLatencyTradeoff": quality and cost["pairedCompactReduction"] >= 0.20,
            "passesDirectGate": direct, "quality": results, **cost}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    cases = {f"{tool}-{level}": physical_rows(tool, rates, f"rtm/two-mode/098/{level}")
             for tool in ("compression", "csv") for level, rates in (("low", (1, 2, 1)), ("high", (2, 3, 2)))}
    data = {"run": "098", "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **run_model(train, calibration, contrasts, signs)}
    scores = summarize(cases, contrasts, signs, record["readouts"], record["timing"])
    if "timingReplication" in record:
        scores["timingReplication"] = timing_summary(record["timingReplication"])
    verify_or_print({**record, "scores": scores}, args.verify)


if __name__ == "__main__":
    main()
