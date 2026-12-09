import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from torch.nn.functional import softplus

from m4_fit_torch import projected_fit
from track_b_moment_initialization import role_signals
from track_b_role_readout import slot_fixture
from track_b_serial_pipeline import TEST_CODEC, TRAIN_CODEC, encode_record, parse, uncompress
from track_b_stage_revision import Observation, StageHistory
from two_mode_factorized import verify_or_print


ARMS = ("perStage", "pooled", "keepAll", "resetAll", "directPerStage")
TRAIN_HAZARD = (1, 13)


def episode_data(split, count, rates, hazard, *, domain="rtm/hidden-stage-revision/107", calibration=False,
                 late_rates=None, paired=False, shared_current_error=False, control_rates=None, plan_choices=False,
                 all_routes=False):
    assert paired or not shared_current_error
    assert control_rates is None or (calibration and paired)
    assert not (plan_choices and all_routes)
    train = split == "train"
    codecs = TRAIN_CODEC if train else TEST_CODEC
    delimiters = (",", ";") if train else ("\t", "|")
    calls = {"decompress": 0, "parse": 0}
    data = []
    for i in range(count):
        draw = hashlib.sha256(f"{domain}/{split}/{i}".encode()).digest()
        earlier = (draw[0] & 1, draw[1] & 1)
        current = tuple((draw[2 + c] & 1) if draw[4 + c] < 16 * hazard[c] else earlier[c] for c in range(2))
        stage, direction = draw[6] & 1, draw[7] & 1
        cell_start = 15 if plan_choices else (14 if paired else 13)
        cells = [[draw[cell_start:cell_start + 9].hex(), draw[cell_start + 9:].hex()]]
        older_record = encode_record(codecs, delimiters, *earlier, cells)
        current_record = encode_record(codecs, delimiters, *current, cells)
        history = StageHistory()

        def read(capture, channel, intended, phase, record, revision=1, expected=cells):
            noise = late_rates if phase == 1 and late_rates is not None else rates
            if capture == 5 and control_rates is not None:
                noise = control_rates
            noise_capture = 4 if shared_current_error and capture == 5 else capture
            effective = intended ^ int(draw[8 + noise_capture] < 16 * noise[channel])
            payload, packet = record
            if channel == 0:
                failed = uncompress(codecs, calls, packet, effective) != payload
            else:
                failed = not parse(delimiters, calls, payload, effective, expected)
            return Observation(capture, channel, phase, intended, int(failed), revision)

        for capture in range(4):
            channel, option = divmod(capture, 2)
            history.record(read(capture, channel, option, 0, older_record))
        before = history.snapshot("scoped", (0, 0))
        fresh = read(4, stage, direction, 1, current_record)
        history.record(fresh)
        if control_rates is not None:
            control_direction = direction ^ 1
            control_cells = [["check" + cells[0][0], cells[0][1]]]
            control = encode_record(codecs, delimiters, control_direction, control_direction, control_cells)
            control_failed = read(5, stage, control_direction, 1, control, expected=control_cells).failed
        elif paired:
            history.record(read(5, stage, direction ^ 1, 1, current_record))
        clean = history.snapshot("scoped", (1, 1))
        if calibration:
            row = {"old": before, "clean": clean}
            if control_rates is not None:
                row["controlFailed"] = control_failed
            data.append(row)
            continue
        dirty = restored = None
        if not train:
            history.record(replace(fresh, failed=fresh.failed ^ 1, revision=2))
            dirty = history.snapshot("scoped", (1, 1))
            history.record(read(4, stage, direction, 1, current_record, revision=3))
            restored = history.snapshot("scoped", (1, 1))
            assert clean == restored and history.snapshot("scoped", (0, 0)) == before
        def call_pipeline(query):
            decoded = uncompress(codecs, calls, current_record[1], query >> 1)
            outcome = int(decoded is None or not parse(delimiters, calls, decoded, query & 1, cells))
            assert outcome == int(current[0] != query >> 1 or current[1] != query & 1)
            return outcome

        if all_routes:
            query = (0, 1, 2, 3)
            target = tuple(call_pipeline(option) for option in query)
        elif plan_choices:
            query = (draw[14] & 3, (draw[14] & 3) ^ 3)
            target = tuple(call_pipeline(option) for option in query)
        else:
            query = i % 3 if train else 3
            target = call_pipeline(query)
        data.append({"old": before, "clean": clean, "dirty": dirty, "restored": restored, "query": query, "target": target})
    digest = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
    return data, {"episodes": count, "hazardSixteenths": list(hazard), "noiseSixteenths": list(rates), "calls": calls, "digest": digest}


def stage_success(strength, transition, old, new, *, late_strength=None):
    older = torch.sigmoid((old[..., 0] - old[..., 1]) * strength)
    prior = (1 - transition) * older + transition * 0.5
    present_strength = strength if late_strength is None else late_strength
    current = torch.sigmoid(torch.logit(prior, eps=1e-12) + (new[..., 0] - new[..., 1]) * present_strength)
    flags = torch.tensor([[False, False], [False, True], [True, False], [True, True]])
    return torch.where(flags, current[:, None], 1 - current[:, None])


def probabilities(strength, transition, old, new, *, late_strength=None):
    success = stage_success(strength, transition, old, new, late_strength=late_strength).prod(dim=2)
    return 0.99 * torch.stack((success, 1 - success), dim=-1) + 0.00485


def transition_params(params, method):
    strength = softplus(params[:2]) + 0.01
    if method == "keepAll":
        transition = params.new_zeros(2)
    elif method == "resetAll":
        transition = params.new_ones(2)
    elif method == "pooled":
        transition = params[2].sigmoid().expand(2)
    else:
        transition = params[2:].sigmoid()
    return strength, transition


def fit(old, new, counts, method):
    start = torch.tensor([1.5, 1.5, 0., 0.], dtype=torch.float64)

    def loss(params):
        p = probabilities(*transition_params(params, method), old, new)[:, :3]
        return -(counts * p.log()).sum() / 3072 + 0.00005 * params.square().mean()

    fitted = projected_fit(start, {"forward": 1, "gradient": 2}, 5504, loss)
    params = torch.tensor(fitted["params"], dtype=torch.float64)
    return transition_params(params, method), fitted["training"]


def run_experiment():
    started = monotonic()
    training, train_meta = episode_data("train", 3072, (1, 2), TRAIN_HAZARD)
    train_old, train_new = (torch.tensor([row[key] for row in training], dtype=torch.float64) for key in ("old", "clean"))
    counts = torch.zeros((len(training), 3, 2), dtype=torch.float64)
    for i, row in enumerate(training):
        counts[i, row["query"], row["target"]] = 1
    assert counts.sum(dim=(0, 2)).tolist() == [1024, 1024, 1024]

    tests = []
    for split, count, rates, hazard in (("nominal", 1536, (1, 2), TRAIN_HAZARD),
                                        ("shifted", 1536, (2, 3), TRAIN_HAZARD),
                                        ("reversed", 1024, (2, 3), tuple(reversed(TRAIN_HAZARD)))):
        data, metadata = episode_data(split, count, rates, hazard)
        inputs = {key: torch.tensor([row[key] for row in data], dtype=torch.float64) for key in ("old", "clean", "dirty", "restored")}
        truth = torch.tensor([row["target"] for row in data])
        noise = torch.tensor(rates, dtype=torch.float64) / 16
        oracle = probabilities(torch.log((1 - noise) / noise), torch.tensor(hazard, dtype=torch.float64) / 16,
                               inputs["old"], inputs["clean"])[:, 3, 1]
        tests.append(({"split": split, **metadata, "oracleBrier": (2 * (oracle - truth).square()).mean().item(), "runs": []}, inputs, truth))

    fits = []
    for seed, signals in role_signals(slot_fixture()).items():
        kernel = -signals["clean"][0]
        learned = {}
        for method in ARMS:
            scale = 1 if method == "directPerStage" else kernel
            params, ledger = fit(train_old * scale, train_new * scale, counts, method)
            learned[method] = params, scale
            fits.append({"seed": seed, "method": method, "strength": params[0].tolist(), "hazard": params[1].tolist(), "ledger": ledger})
        for report, inputs, truth in tests:
            row = {"seed": seed}
            for method, (params, scale) in learned.items():
                p = {key: probabilities(*params, inputs["old"] * scale, inputs[key] * scale)[:, 3, 1]
                     for key in ("clean", "dirty", "restored")}
                row[method] = {key: (2 * (value - truth).square()).mean().item() for key, value in p.items()}
                row[method]["repairError"] = (p["clean"] - p["restored"]).abs().max().item()
            report["runs"].append(row)

    sections = [report for report, _, _ in tests]
    for report in sections:
        report["median"] = {method: {key: median(row[method][key] for row in report["runs"]) for key in ("clean", "dirty", "restored")}
                            for method in ARMS}
    keep = True
    for report in sections[:2]:
        values = {method: report["median"][method]["clean"] for method in ARMS}
        candidate = values["perStage"]
        keep = keep and all(values[method] - candidate >= margin for method, margin in
                            (("keepAll", 0.02), ("resetAll", 0.02), ("pooled", 0.01)))
        keep = keep and candidate - values["directPerStage"] <= 0.02
    keep = keep and all(row["perStage"]["repairError"] <= 1e-6 for report in sections for row in report["runs"])
    assert monotonic() - started <= 120
    return {"run": "107", "keepPerStage": keep, "training": train_meta, "splits": sections, "fits": fits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(run_experiment(), parser.parse_args().verify)
