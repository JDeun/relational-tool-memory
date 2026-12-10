import argparse
from fractions import Fraction
import json
from pathlib import Path
import random
import signal
from statistics import median
from time import monotonic, perf_counter_ns

import torch

from directional_reliability import (
    CONTRASTS, PROBES, REVERSED_DIRECTIONS, composed_forecast,
    failure_probability, joint_table, known_input_errors,
)
from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_channel_interaction import HELD, MASK, PROMPT, calibrated
from qwen_physical_lora import encode, logits, text_inputs, train_lora
from qwen_physical_readout import physical_rows
from two_mode_factorized import verify_or_print
from two_mode_query_completion import expected_bits


DOMAIN = "rtm/two-mode/134"
HOLDOUT = "Is this decoder likely to fail? Answer:"
ARM_NAMES = ("legacy", "directional", "text")
TEACHER_ARMS = ("directional", "text", "softDirectional", "softText")
TEXT_ARMS = {"text", "softText"}
TRAIN_RATES = (("a", (1, 5, 2, 4, 1)), ("b", (5, 1, 4, 2, 2)), ("c", (2, 6, 1, 5, 3)))
HELD_RATES = (("left", (1, 7, 2, 6, 2)), ("right", (6, 2, 7, 1, 3)))
TRAIN_EPISODES = 120
EVAL_EPISODES = 1024
TOKEN_CAP = 20000


def cohort(tool, profile, rates, partitions, *, domain=DOMAIN):
    counts, digest = known_input_errors(tool, profile, rates, domain=domain)
    estimates = tuple(Fraction(count + 1, PROBES + 2) for count in counts)
    datasets = {name: physical_rows(tool, rates, f"{domain}/{name}/{profile}", episode_count=size)
                for name, size in partitions.items()}
    return {"rates": estimates, "rows": {name: rows for name, (rows, _) in datasets.items()},
            "identity": {"tool": tool, "profile": profile, "probeDigest": digest, "errors": counts,
                         "probeCalls": PROBES * len(rates),
                         "data": {name: meta for name, (_, meta) in datasets.items()}}}


def decoder_vectors(arm, estimates):
    if arm == "legacy":
        _, label_at_zero = expected_bits(HELD, HELD, HELD, MASK)
        sign = 2 * label_at_zero - 1
        values = [(a, b, sign * a * b) for a, b in CONTRASTS]
    else:
        means, probabilities = composed_forecast(estimates)
        values = [(float(a), float(b), float(2 * p - 1)) for (a, b, _), p in zip(means, probabilities, strict=True)]
    vectors = torch.zeros((16, 64))
    vectors[:, :3] = torch.tensor(values).mul(1000).round().div(250)
    return vectors


def text_prompt(row, question):
    a, b, c = (float(value) for value in row)
    return f"Evidence {a:+.3f},{b:+.3f}. Failure signal {c:+.3f}. {question}"


def measure(checkpoint, training, evaluation, *, questions=(PROMPT, HOLDOUT), timing_case=("csv-left", HOLDOUT, 13421),
            aligner=None, soft_targets=None):
    import transformers

    from qwen_bridge import fit_affine, fit_memory_bridge

    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    assert next(model.parameters()).dtype == torch.float32
    signal.alarm(600)
    started = monotonic()
    tokenizer.padding_side = "left"
    layer_path = f"model.language_model.layers.{AFTER_LAYER}"
    layer = model.get_submodule(layer_path).self_attn.o_proj
    original = layer.weight

    def tokens(text):
        return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    prefixes = {question: tokens(question) for question in questions}
    ids = [tokens(answer).item() for answer in (" no", " yes")]
    assert ids[0] != ids[1]
    y = torch.stack([case["rows"]["train"][:, 3] for case in training], dim=1).flatten().to(device)
    arms = ARM_NAMES
    if soft_targets is not None:
        assert soft_targets.shape == (len(y), 2) and torch.allclose(soft_targets.sum(dim=1), torch.ones(len(y)))
        assert ((soft_targets >= 0) & (soft_targets <= 1)).all()
        soft_targets = soft_targets.to(device)
        arms = TEACHER_ARMS
    cal_y = torch.cat([case["rows"]["calibration"][:, 3] for case in training]).tolist()
    cal_i = torch.cat([case["rows"]["calibration"][:, 0] + 16 * i for i, case in enumerate(training)])
    fits, bridges, reports = {}, {}, {}
    merged = {}
    for arm in arms:
        train_tables = [decoder_vectors(arm, case["rates"]) for case in training]
        memory = torch.stack([table[case["rows"]["train"][:, 0]] for table, case in
                              zip(train_tables, training, strict=True)], dim=1).flatten(0, 1)
        targets = soft_targets if arm in ("softDirectional", "softText") else y
        if arm in TEXT_ARMS:
            merged[arm], fit = train_lora(model, layer, tokenizer, ids, memory, targets,
                                          render=lambda row: text_prompt(row, PROMPT), token_cap=TOKEN_CAP)
        else:
            bridge, fit = fit_memory_bridge(model, prefixes[PROMPT], ids, memory.to(device), targets, batch_size=6,
                                            layer_path=layer_path)
            bridges[arm] = bridge
            fit["inputTokens"] = fit["paddedTokens"] = len(y) * prefixes[PROMPT].numel()
        fits[arm] = fit

    def predict(arm, rows, question):
        if arm in TEXT_ARMS:
            batch = encode(tokenizer, text_inputs(rows, lambda row: text_prompt(row, question)))
            lengths = batch.attention_mask.sum(dim=1).tolist()
            raw = logits(model, batch.to(device))
        else:
            prefix = prefixes[question]
            raw = bridges[arm].logits(model, prefix.repeat(len(rows), 1), rows.to(device))
            lengths = [prefix.numel()] * len(rows)
        return raw[:, ids].double().diff(dim=1).flatten(), lengths

    def table(arm, rows, question):
        with torch.no_grad():
            return [value for chunk in rows.split(8) for value in predict(arm, chunk, question)[0].tolist()]

    try:
        for arm in arms:
            layer.weight = merged.get(arm, original)
            cal = torch.cat([decoder_vectors(arm, case["rates"]) for case in training])
            cal_odds = table(arm, cal, PROMPT)
            mapping = fit_affine([cal_odds[i] for i in cal_i.tolist()], cal_y)
            calibration = {"calibration": mapping}
            if aligner is not None:
                anchors = {q: cal_odds if q == PROMPT else table(arm, cal, q) for q in questions}
                calibration.update(anchorOdds=anchors, posteriorCalibration=aligner(anchors))
            readouts = {}
            for key, case in evaluation.items():
                estimates = case["rates"]
                initial = decoder_vectors(arm, estimates)
                stale = decoder_vectors(arm, tuple(estimates[i] for i in REVERSED_DIRECTIONS))
                restored = decoder_vectors(arm, estimates)
                readouts[key] = {question: {revision: table(arm, vectors, question)
                                            for revision, vectors in (("initial", initial), ("stale", stale),
                                                                      ("restored", restored))}
                                 for question in questions}
            reports[arm] = {**calibration, "readouts": readouts}

        arms = ("softDirectional", "softText") if soft_targets is not None else ("directional", "text")
        key, question, seed = timing_case
        timing_vectors = decoder_vectors("directional", evaluation[key]["rates"])
        samples = {arm: [] for arm in arms}
        measured_tokens = {arm: [] for arm in arms}
        maximum_deltas = dict.fromkeys(arms, 0.0)
        mappings = {arm: reports[arm].get("posteriorCalibration", {}).get(question, reports[arm]["calibration"])
                    for arm in arms}
        expected = {arm: calibrated(reports[arm]["readouts"][key][question]["initial"],
                                    mappings[arm])[:, 1].tolist() for arm in arms}
        rng = random.Random(seed)
        with torch.no_grad():
            for repeat in range(4):
                for i, features in enumerate(timing_vectors[:, :3].tolist()):
                    order = list(arms)
                    rng.shuffle(order)
                    for arm in order:
                        layer.weight = merged.get(arm, original)
                        torch.cuda.synchronize(device)
                        start = perf_counter_ns()
                        vector = torch.zeros((1, 64))
                        vector[0, :3] = torch.tensor(features)
                        odds, lengths = predict(arm, vector, question)
                        fit = mappings[arm]
                        probability = (odds * fit["scale"] + fit["bias"]).sigmoid().item()
                        torch.cuda.synchronize(device)
                        duration = perf_counter_ns() - start
                        maximum_deltas[arm] = max(maximum_deltas[arm], abs(probability - expected[arm][i]))
                        if repeat:
                            samples[arm].append(duration)
                            measured_tokens[arm].extend(lengths)
    finally:
        layer.weight = original
    assert max(maximum_deltas.values()) <= 1e-4
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert monotonic() - started <= 600
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "files": FILES, "gpu": torch.cuda.get_device_name(device),
            "device": "cuda", "precision": "float32", "pytorch": torch.__version__,
            "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "fits": fits, "reports": reports, "timing": {"samplesNs": samples, "tokens": measured_tokens,
                                                      "singleVsBatchError": maximum_deltas}}


def validate_run(record):
    assert (record["model"], record["revision"], record["files"]) == (MODEL, REVISION, FILES)
    assert (record["gpu"], record["device"], record["precision"], record["transformers"]) == (
        "NVIDIA GB10", "cuda", "float32", "5.14.0")
    for name, fit in record["fits"].items():
        assert 0 < fit["inputTokens"] <= fit["paddedTokens"] <= TOKEN_CAP
        if name in TEXT_ARMS:
            assert fit["parameters"] == 64512 and len(fit["trainLoss"]) == 60
            assert fit["rank"] == 21 and fit["mergedMaxLogOddsError"] <= 2e-4
        else:
            assert fit["parameters"] == 66625 and fit["training_forwards"] == fit["backwards"] == 60
            assert fit["projection_norm"] <= 1 / 8


def timing_summary(timing, arms=("directional", "text")):
    assert max(timing["singleVsBatchError"].values()) <= 1e-4
    a, b = (timing["samplesNs"][name] for name in arms)
    ta, tb = (timing["tokens"][name] for name in arms)
    assert all(len(measurements) == 48 and min(measurements) > 0 for measurements in (a, b, ta, tb))
    return {"latencyMedianMs": dict(zip(arms, (median(a) / 1e6, median(b) / 1e6), strict=True)),
            "pairedLatencyGain": 1 - median(x / y for x, y in zip(a, b, strict=True)),
            "tokenGain": 1 - sum(ta) / sum(tb)}


def summarize(evaluation, record):
    validate_run(record)
    rows = []
    for cohort_index, (key, case) in enumerate(evaluation.items()):
        clean, dirty, reread, y = case["rows"]["evaluation"].T
        direct, summary = joint_table(case["rates"])
        direct_p = torch.tensor([float(p) for p in failure_probability(direct)], dtype=torch.float64)
        summary_p = torch.tensor([float(p) for p in failure_probability([summary[contrast] for contrast in CONTRASTS])],
                                 dtype=torch.float64)
        for i, question in enumerate((PROMPT, HOLDOUT)):
            predictions = {"direct": direct_p[clean], "summary": summary_p[clean]}
            repairs = {}
            for arm in ARM_NAMES:
                result = record["reports"][arm]
                raw = result["readouts"][key][question]
                initial, stale, restored = (calibrated(raw[field], result["calibration"])[:, 1]
                                             for field in ("initial", "stale", "restored"))
                predictions[arm] = initial[clean]
                repairs[arm] = {"maxError": (initial[clean] - restored[reread]).abs().max().item(),
                                "wrongBindingBrier": (2 * (stale[clean] - y).square()).mean().item(),
                                "wrongRecordBrier": (2 * (initial[dirty] - y).square()).mean().item()}
            loss = {arm: 2 * (p - y).square() for arm, p in predictions.items()}
            draws = torch.randint(EVAL_EPISODES, (2000, EVAL_EPISODES),
                                  generator=torch.Generator().manual_seed(13411 + 2 * cohort_index + i))
            improvement = loss["legacy"] - loss["directional"]
            lower = improvement[draws].mean(dim=1).kthvalue(100).values.item()
            gain = improvement.mean().item()
            upper = {arm: (loss["directional"] - loss[arm])[draws].mean(dim=1).kthvalue(1900).values.item()
                     for arm in ("direct", "text")}
            accuracy = {arm: ((p > 0.5) == y).double().mean().item() for arm, p in predictions.items()}
            rows.append({"cohort": key, "question": question, "brier": {arm: v.mean().item() for arm, v in loss.items()},
                         "accuracy": accuracy, "gainOverLegacy": gain, "lower95": lower,
                         "upperCandidateDifference": upper, "replay": repairs,
                         "keep": gain >= 0.02 and lower > 0 and max(upper.values()) <= 0.02
                         and max(r["maxError"] for r in repairs.values()) <= 1e-6})
    timing = timing_summary(record["timing"])
    return {**timing, "rows": rows,
            "keep": timing["pairedLatencyGain"] >= 0.20 and timing["tokenGain"] >= 0.25
            and all(row["keep"] for row in rows if row["question"] == HOLDOUT)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training = [cohort("compression", name, rates, {"train": TRAIN_EPISODES, "calibration": TRAIN_EPISODES})
                for name, rates in TRAIN_RATES]
    evaluation = {f"{tool}-{name}": cohort(tool, name, rates, {"evaluation": EVAL_EPISODES})
                  for tool in ("compression", "csv") for name, rates in HELD_RATES}
    identities = [case["identity"] for case in (*training, *evaluation.values())]
    calls = sum(x["probeCalls"] + sum(y["calls"] for y in x["data"].values()) for x in identities)
    assert calls == 37856
    data = {"run": "134", "decoderCalls": calls, "cohorts": identities}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(args.checkpoint, training, evaluation)}
    verify_or_print({**record, "scores": summarize(evaluation, record)}, args.verify)


if __name__ == "__main__":
    main()
