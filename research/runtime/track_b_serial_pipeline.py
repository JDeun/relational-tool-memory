import argparse
import bz2
import csv
from functools import partial
import gzip
import hashlib
import io
import json
import lzma
from pathlib import Path
from statistics import median
from time import monotonic
import zlib

import torch

from m4_fit_torch import projected_fit
from track_b_moment_initialization import moment_initial, role_signals
from track_b_query_completion import fit_readout
from track_b_role_readout import slot_fixture
from two_mode_factorized import brier, initial, probabilities, verify_or_print
from two_mode_query_completion import complete_query


ARMS = ("shared102", "pipeline", "direct")
TRAIN_CODEC = ((zlib.compress, zlib.decompress), (gzip.compress, gzip.decompress))
TEST_CODEC = ((bz2.compress, bz2.decompress), (partial(lzma.compress, preset=0), lzma.decompress))


def encode_record(codecs, delimiters, format_id, delimiter_id, cells):
    stream = io.StringIO(newline="")
    csv.writer(stream, delimiter=delimiters[delimiter_id], lineterminator="\n").writerows(cells)
    payload = stream.getvalue().encode("ascii")
    return payload, codecs[format_id][0](payload)


def uncompress(codecs, calls, packet, option):
    calls["decompress"] += 1
    try:
        return codecs[option][1](packet)
    except (zlib.error, OSError, EOFError, lzma.LZMAError):
        return None


def parse(delimiters, calls, source, option, expected):
    calls["parse"] += 1
    return list(csv.reader(io.StringIO(source.decode("ascii"), newline=""), delimiter=delimiters[option])) == expected


def physical_pipeline(split, length, rates):
    train = split == "train"
    codecs = TRAIN_CODEC if train else TEST_CODEC
    delimiters = (",", ";") if train else ("\t", "|")
    records = []
    calls = {"decompress": 0, "parse": 0}

    for i in range(length):
        draw = hashlib.sha256(f"rtm/two-mode/103/{split}/{i}".encode()).digest()
        format_id, delimiter_id = draw[0] & 1, draw[1] & 1
        cells = [[draw[6:19].hex(), draw[19:].hex()]]
        payload, packet = encode_record(codecs, delimiters, format_id, delimiter_id, cells)
        options = [(j & 1) ^ int(draw[2 + j] < 16 * rates[j // 2]) for j in range(4)]
        support = [int(uncompress(codecs, calls, packet, option) != payload) for option in options[:2]]
        support.extend(int(not parse(delimiters, calls, payload, option, cells)) for option in options[2:])
        assert support == [int(option != format_id) for option in options[:2]] + [int(option != delimiter_id) for option in options[2:]]
        query = i % 3 if train else 3
        compression_option, parse_option = query >> 1, query & 1
        materialized = uncompress(codecs, calls, packet, compression_option)
        outcome = int(materialized is None or not parse(delimiters, calls, materialized, parse_option, cells))
        assert outcome == int(format_id != compression_option or delimiter_id != parse_option)
        clean = sum(value << j for j, value in enumerate(support))
        restored = None
        if not train:
            corrected = int(uncompress(codecs, calls, packet, options[0]) != payload)
            restored = (clean & ~1) | corrected
            assert restored == clean
        records.append((clean, query, outcome, restored))

    assert calls["decompress"] == length * (3 if train else 4)
    assert 2 * length <= calls["parse"] <= 3 * length
    digest = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    return records, {"episodes": length, "noiseSixteenths": list(rates), "calls": calls, "digest": digest}


def stage_probabilities(params, signals, direct):
    if direct:
        by_stage = (signals[:, :, 0] - signals[:, :, 1]) * params[:2]
    else:
        by_stage = (signals * params[:4].reshape(2, 2)).sum(dim=2) + params[4:6]
    direction = signals.new_tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    success = (-by_stage[:, None] * direction).sigmoid().prod(dim=2)
    return 0.99 * torch.stack((success, 1 - success), dim=-1) + 0.00485


def fit_stage_reader(seed, signals, counts, direct):
    strength = 0.4 + 0.1 * initial(seed)[:2].abs()
    params = torch.zeros(12, dtype=torch.float64)
    direction = strength if direct else torch.stack((strength, -strength), dim=1).flatten()
    params[:len(direction)] = direction

    def loss(weights):
        p = stage_probabilities(weights, signals, direct)[:, :3]
        return -(counts * p.log()).sum() / 3072 + 0.00005 * weights.square().mean()

    return projected_fit(params, {"forward": 1, "gradient": 2}, 5504, loss)


def fit_pipeline(seed, role, raw, counts):
    seen = [0, 1, 2]
    counts = counts[:, seen]
    start, _ = moment_initial(initial(seed), role["clean"], counts, seen)
    shared = fit_readout(start, role["clean"], counts, seen, "queryTable", anchor_interaction=True)
    params = torch.tensor(shared["params"], dtype=torch.float64)
    completed, denominator, _ = complete_query(params, 3)
    results = {"shared102": {"training": shared["training"], "denominator": denominator}}
    forecasts = {"shared102": {state: probabilities(completed, signals, "queryTable")[:, 3] for state, signals in role.items()}}

    for arm, current in (("pipeline", role), ("direct", raw)):
        direct = arm == "direct"
        fit = fit_stage_reader(seed, current["clean"], counts, direct)
        fitted = torch.tensor(fit["params"], dtype=torch.float64)
        forecasts[arm] = {state: stage_probabilities(fitted, signals, direct)[:, 3] for state, signals in current.items()}
        results[arm] = {"training": fit["training"]}

    for arm, states in forecasts.items():
        results[arm]["probabilities"] = {state: p.tolist() for state, p in states.items()}
        results[arm]["repairError"] = (states["clean"] - states["restored"]).abs().max().item()
    return results, forecasts


def experiment():
    started = monotonic()
    training, metadata = physical_pipeline("train", 3072, (1, 2))
    counts = torch.zeros((16, 4, 2), dtype=torch.float64)
    for pattern, query, target, _ in training:
        counts[pattern, query, target] += 1
    assert counts.sum(dim=(0, 2)).tolist() == [1024, 1024, 1024, 0]
    evaluations = []
    for split, rates in (("nominal", (1, 2)), ("shifted", (2, 3))):
        records, data = physical_pipeline(split, 1024, rates)
        weights = torch.zeros((16, 2), dtype=torch.float64)
        for pattern, query, target, restored in records:
            assert query == 3 and pattern == restored
            weights[pattern, target] += 1 / len(records)
        assert weights.sum() == 1
        evaluations.append(({"condition": split, **data, "scores": []}, weights))

    patterns = torch.tensor([[n >> i & 1 for i in range(4)] for n in range(16)], dtype=torch.float64)
    clean = (2 * patterns - 1).reshape(16, 2, 2)
    raw = {"clean": clean, "dirty": clean[torch.arange(16) ^ 1], "restored": clean}
    records = []
    for seed, slots in role_signals(slot_fixture()).items():
        role = {state: slots[state] for state in raw}
        report, forecasts = fit_pipeline(seed, role, raw, counts)
        records.append({"seed": seed, "readouts": report})
        for row, law in evaluations:
            row["scores"].append({"seed": seed, **{arm: {state: brier(p, law) for state, p in predictions.items()}
                                                   for arm, predictions in forecasts.items()}})

    conditions = [row for row, _ in evaluations]
    for row in conditions:
        row["median"] = {arm: {state: median(seed[arm][state] for seed in row["scores"]) for state in raw} for arm in ARMS}
    keep = all(row["median"]["shared102"]["clean"] - row["median"]["pipeline"]["clean"] >= 0.05
               and row["median"]["pipeline"]["clean"] - row["median"]["direct"]["clean"] <= 0.02 for row in conditions)
    keep = keep and all(case["readouts"]["pipeline"]["repairError"] <= 1e-6 for case in records)
    assert monotonic() - started <= 120
    return {"run": "103", "keepPipeline": keep, "training": metadata, "heldout": conditions, "fits": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
