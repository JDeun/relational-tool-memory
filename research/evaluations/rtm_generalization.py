import argparse
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from configparser import ConfigParser, DuplicateOptionError
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import signal
from statistics import mean
import sys
from time import monotonic

from pyarrow.parquet import read_table
import torch

from rtm_service.model import QwenRuntime, proposal, result

from causal_relation_memory import CausalRelationMemory
from learned_relation_proposals import table
from qwen_archive_matched_dora import render, shared_value
from qwen_joint_pair import model_input
from qwen_joint_pair_dispatch import probability
from qwen_joint_triple_readout import CALIBRATION, QUESTIONS, addressed, fit_coefficients
from qwen_physical_lora import encode, logits


ARC_DIGEST = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
BITS = tuple(product((0, 1), repeat=7))
TOOLS = {
    "base64": ("and", "Python decodes a Base64 string with optional strict alphabet validation.",
               "the input contains a byte outside the Base64 alphabet"),
    "ini": ("and", "Python reads an INI configuration with optional strict duplicate checks.",
            "the same option occurs twice within a section"),
    "utf8": ("or", "Python validates UTF-8 by decoding a prefix and a suffix as one buffer.",
             "the suffix contains an invalid UTF-8 byte"),
}


def specimen(tool, first, latent, marker):
    payload = f"sample-{marker}".encode()
    if tool == "base64":
        # Insert the invalid byte beside valid Base64 data without changing padding.
        encoded = b64encode(payload)
        return bool(first), encoded[:4] + b"!" * latent + encoded[4:]
    if tool == "ini":
        return bool(first), f"[sample]\nitem={marker}\n" + "item=alternate\n" * latent
    return payload + (b"\xff" if first else b"ok"), b"\xfe" if latent else b"ok"


def reject(tool, raw):
    setting, data = raw
    if tool == "base64":
        try:
            b64decode(data, validate=setting)
        except Base64Error:
            return 1
    elif tool == "ini":
        try:
            ConfigParser(strict=setting).read_string(data)
        except DuplicateOptionError:
            return 1
    else:
        return invalid_utf8(setting + data)
    return 0


def invalid_utf8(raw):
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return 1
    return 0


def measure(tool, raw):
    _, data = raw
    if tool == "base64":
        return int(b"!" in data)
    if tool == "ini":
        return int(sum(line.startswith("item=") for line in data.splitlines()) > 1)
    return invalid_utf8(data)


def native_episode(tool, op, seed, proposer, instrument_rank, forecast):
    rng = Random(f"rtm/195/{tool}/{seed}")
    observed, truths, (anchor, *_) = table(7, 2, op, rng, lambda _rule, _bits: 0)
    true_rule = truths[0]
    actual, = set(true_rule[1]) - {anchor}
    allowed = [index for index in range(7) if index != anchor]

    def read(bits, marker):
        return reject(tool, specimen(tool, bits[actual], bits[anchor], marker))

    raw_rows = [(bits[:anchor] + bits[anchor + 1:], specimen(tool, bits[actual], bits[anchor], f"observed-{i}"))
                for i, (bits, _) in enumerate(observed)]
    projected = [(bits, reject(tool, raw)) for bits, raw in raw_rows]
    before = CausalRelationMemory(projected, proposer).read()
    assert before is None
    if instrument_rank != 0:
        return {"seed": seed, "abstained": True, "correct": False, "selected": None, "checks": []}, []
    records = [(bits[:anchor] + (measure(tool, raw),) + bits[anchor:], outcome)
               for (bits, raw), (_, outcome) in zip(raw_rows, projected, strict=True)]
    memory = CausalRelationMemory(records, proposer)
    checks = memory.confirm(lambda bits: read(bits, "intervention"), allowed, 2)
    row = memory.read()
    initial_forecast = forecast(row.point(BITS[0])) if row else None
    memory.retract()
    withheld = memory.read() is None
    memory.confirm(lambda bits: read(bits, "reread"), allowed, 2)
    corrected = memory.read()
    corrected_forecast = forecast(corrected.point(BITS[0])) if corrected else None
    queries = [(row.point(bits), read(bits, f"held-{i}")) for i, bits in enumerate(BITS)] if row else []
    if queries:
        assert all(point is not None for point, _ in queries)
    return {"seed": seed, "abstained": row is None, "correct": row is not None and row.rule == true_rule,
            "expected": true_rule, "selected": row.rule if row else None, "checks": checks,
            "withheldAfterRetraction": withheld,
            "restored": row is not None and corrected == row and corrected_forecast == initial_forecast}, queries


def unsupported(proposer):
    audits = []
    for seed in range(4):
        relevant = Random(f"rtm/195/unsupported/{seed}").sample(range(7), 3)

        def read(bits):
            raw = b" ".join(b"\xff" if bits[index] else b"ok" for index in relevant)
            return invalid_utf8(raw)

        memory = CausalRelationMemory([(bits, read(bits)) for bits in BITS], proposer)
        checks = memory.confirm(read, range(7), 2)
        audits.append({"seed": seed, "checks": checks, "abstained": memory.read() is None})
    return audits


def read_probabilities(runtime, points):
    arms = {key: {} for key in ("rtm", "text", "withoutRate", "direct")}
    tokens = {key: {} for key in ("rtm", "text", "withoutRate")}
    anchors = [(b, p) for p in CALIBRATION for b in (0, 1)]
    for arm in tokens:
        anchor_rows, target_rows = [], []
        for left in (0, 1):
            question = QUESTIONS[0].replace("{a}", str(left))
            query = [(b, p) for a, b, p in points if a == left]
            pairs = anchors + query
            prompts = [question.format(cue=b) for b, _ in pairs]
            if arm == "text":
                prompts = [render(text, p) for text, (_, p) in zip(prompts, pairs, strict=True)]
            vectors = None
            if arm == "rtm":
                prompts, vectors = model_input([addressed(b, p) for b, p in pairs], question, "addressed", torch.device("cpu"))
            batch = encode(runtime.tokenizer, prompts)
            raw = bridge_logits(runtime, batch, vectors) if vectors is not None else logits(runtime.model, batch)
            odds = raw[:, runtime.columns].diff(dim=1).flatten().tolist()
            anchor_rows.append(odds[:len(anchors)])
            target_rows.extend((left, b, p, value) for (b, p), value in zip(query, odds[len(anchors):], strict=True))
            counts = batch.attention_mask.sum(dim=1).tolist()[len(anchors):]
            tokens[arm].update(((left, *point), count) for point, count in zip(query, counts, strict=True))
        if arm == "withoutRate":
            arms[arm] = {(a, b, p): torch.sigmoid(torch.tensor(odds, dtype=torch.float64)).item()
                         for a, b, p, odds in target_rows}
        else:
            _, centers, slopes = fit_coefficients({"oddsByLeft": anchor_rows}, CALIBRATION)
            arms[arm] = {(a, b, p): probability(odds, centers[a][b], slopes[a][b]) for a, b, p, odds in target_rows}
    arms["direct"] = {point: point[2] for point in points}
    return arms, tokens


def bridge_logits(runtime, batch, memory):
    return runtime.bridge.logits(runtime.model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                 position_ids=batch.position_ids)


def tool_suite(runtime):
    proposer = proposal()
    episodes, held = {}, {}
    for tool, (op, purpose, measurement) in TOOLS.items():
        options = [measurement, "a summary heading uses dark gray", "the progress bar renders a percentage"]
        # Vary placement so a positional tie cannot always choose the correct instrument.
        selections, observations = [], []
        for seed in range(4):
            offset = seed % len(options)
            ordered = options[offset:] + options[:offset]
            rank = runtime.instruments(purpose, ordered)
            selection = options.index(ordered[rank[0]])
            episode, queries = native_episode(tool, op, seed, proposer, selection, runtime.forecast)
            selections.append({**episode, "instrument": ordered[rank[0]]})
            observations.extend(((a, b, shared_value(p)), outcome) for (a, b, p), outcome in queries)
        episodes[tool], held[tool] = selections, observations

    points = sorted({point for queries in held.values() for point, _ in queries})
    probabilities, tokens = read_probabilities(runtime, points)
    groups = {}
    for tool, queries in held.items():
        brier = {arm: mean((values[point] - outcome) ** 2 for point, outcome in queries)
                 for arm, values in probabilities.items()} if queries else {}
        structural = (sum(episode["correct"] for episode in episodes[tool]) >= 3
                      and all(episode["abstained"] or (episode["correct"] and episode["restored"]
                              and episode["withheldAfterRetraction"]) for episode in episodes[tool]))
        groups[tool] = {"episodes": episodes[tool], "held": len(queries), "brier": brier,
                        "tokenMeans": {arm: mean(counts[point] for point, _ in queries)
                                       for arm, counts in tokens.items()} if queries else {},
                        "structuralPass": structural, "keep": structural and brier["text"] - brier["rtm"] >= 0.01
                        and brier["rtm"] - brier["direct"] <= 0.01}
    unknown = unsupported(proposer)
    return {"groups": groups, "unsupported": unknown, "keep": all(group["keep"] for group in groups.values())
            and all(row["abstained"] for row in unknown)}


def arc_suite(runtime, path):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == ARC_DIGEST
    rows = [row for row in read_table(BytesIO(raw)).to_pylist() if len(row["choices"]["text"]) == 4]
    selected = sorted(rows, key=lambda row: sha256(f'rtm/195/{row["id"]}'.encode()).digest())[:64]
    answers = [runtime.tokenizer(f" {label}", add_special_tokens=False).input_ids for label in "ABCD"]
    assert len(selected) == 64 and all(len(ids) == 1 for ids in answers)
    columns = [ids[0] for ids in answers]
    max_error, cases = 0.0, []
    for offset in range(0, len(selected), 8):
        subset = selected[offset:offset + 8]
        prompts, labels = [], []
        for row in subset:
            choices = "\n".join(f"{label}. {choice}" for label, choice in zip("ABCD", row["choices"]["text"], strict=True))
            prompts.append(f'Question: {row["question"]}\n{choices}\nAnswer:')
            labels.append(row["choices"]["label"].index(row["answerKey"]))
        batch = encode(runtime.tokenizer, prompts)
        base = logits(runtime.model, batch)
        runtime.forecast((0, 1, 0.875))
        isolated = logits(runtime.model, batch)
        max_error = max(max_error, (isolated - base).abs().max().item())
        addresses = [addressed(i % 2, (0.125, 0.875)[(i // 2) % 2]) for i in range(len(subset))]
        _, memory = model_input(addresses, QUESTIONS[0].replace("{a}", "0"), "addressed", torch.device("cpu"))
        forced = bridge_logits(runtime, batch, memory)
        for row, label, clean, actual, intervention in zip(subset, labels, base[:, columns], isolated[:, columns],
                                                          forced[:, columns], strict=True):
            entry = {"id": row["id"], "correctOption": label}
            for key, output in (("base", clean), ("isolated", actual), ("forced", intervention)):
                entry[key] = {"answer": output.argmax().item(), "loss": -output.double().log_softmax(dim=0)[label].item()}
            cases.append(entry)
    scores = {arm: {"accuracy": mean(row[arm]["answer"] == row["correctOption"] for row in cases),
                    "logLoss": mean(row[arm]["loss"] for row in cases)} for arm in ("base", "isolated", "forced")}
    return {"cases": cases, "scores": scores, "maxVocabLogitDifference": max_error, "isolationPass": max_error == 0,
            "forcedKeep": scores["forced"]["accuracy"] - scores["base"]["accuracy"] >= 0.05
            and scores["base"]["logLoss"] - scores["forced"]["logLoss"] >= 0.01}


def main():
    parser = argparse.ArgumentParser(description="Run the preregistered RTM generalization evaluation.")
    parser.add_argument("--arc", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    started = monotonic()
    with torch.inference_mode():
        runtime = QwenRuntime(args.checkpoint)
        tools = tool_suite(runtime)
        print("Native tool evaluation finished. Running the ARC comparison.", file=sys.stderr)
        arc = arc_suite(runtime, args.arc)
    print(json.dumps({"run": 195, "model": runtime.identity, "weightsDigest": result(183)["weightsDigest"],
                      "arcDatasetSha256": ARC_DIGEST, "platform": platform.platform(), "torch": torch.__version__,
                      "seconds": monotonic() - started, "tools": tools, "arc": arc}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
