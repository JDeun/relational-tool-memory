"""Separate CPU stages. Never import the generator on the Dory worker."""

import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_jetty_capture as capture_ops
import rtm_repair_memodaydory_jetty_policy as policy
import torch
from rtm_repair_memodaydory_jetty_calls import emit, read, verify, visits

REG = "5402e28f7dcbdaae5280305e5c2bbce67cfe2817"


def save(dest, stem, src, files, arrays):
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite private data")
    io.save(
        dest / (stem + ".json"),
        {
            "registration": REG,
            "stage": stem,
            "inputs": {f: io.sha(src / f) for f in files},
            "dory": core.REV,
            "torch": torch.__version__,
            "timed": False,
        },
        arrays,
    )


def checked(dest, src, stem):
    hashes = {
        f: h
        for h, f in (
            line.split() for line in (src / (stem + ".sha256")).read_text().splitlines()
        )
    }
    header = read(dest, stem)
    if (
        header["registration"] != REG
        or header["stage"] != stem
        or header["dory"] != core.REV
        or hashes[stem + ".npz"] != header["raw"]
    ):
        raise ValueError("Mismatched sealed bundle")
    for file, digest in header["inputs"].items():
        if (src / file).is_file() and io.sha(src / file) != digest:
            raise ValueError("Changed input")
    return io.load(dest / (stem + ".json"), hashes[stem + ".json"])


def capture(src, dest):
    capture_ops.capture(src, dest, save)


def select(src, dest):
    if any(
        (src / f).exists()
        for f in ("choices.json", "predictions.json", "probes.json", "targets.json")
    ):
        raise ValueError("Unsealed access")
    cache = checked(dest, src, "capture")
    hist = read(src, "history")
    data, choices = policy.policy(
        cache, hist, read(src, "branches"), read(src, "train")
    )
    visits(choices)
    save(
        dest,
        "policy",
        src,
        [
            "prompts.json",
            "history.json",
            "branches.json",
            "train.json",
            "capture.sha256",
        ],
        data,
    )
    emit(dest, "choices", choices)


def answer(src, dest):
    if any((src / f).exists() for f in ("targets.json", "predictions.json")):
        raise ValueError("Targets are still locked")
    verify(src, "policy", "choices")
    raw = checked(dest, src, "policy")
    scores, predictions = policy.forecast(
        raw, read(src, "choices"), read(src, "probes")
    )
    save(
        dest, "forecast", src, ["choices.json", "probes.json", "policy.sha256"], scores
    )
    emit(dest, "predictions", predictions)


def replay(src, dest):
    verify(src, "policy", "choices")
    verify(src, "forecast", "predictions")
    cache = checked(dest, src, "capture")
    raw = checked(dest, src, "policy")
    scores = checked(dest, src, "forecast")
    choices = read(src, "choices")
    predictions = read(src, "predictions")
    detail, proof = policy.forecast(raw, choices, read(src, "probes"))
    if (
        proof != predictions
        or scores.keys() != detail.keys()
        or any(not np.array_equal(detail[k], v) for k, v in scores.items())
    ):
        raise ArithmeticError("Archived replay changed scores")
    stats = policy.summarize(
        cache, raw, scores, choices, predictions, read(src, "targets")
    )
    emit(dest, "stats", stats)
    print("completed replay", flush=True)


def run(stage, src, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(
        (dest / (stage + ext)).exists() for ext in (".npz", ".json")
    ):
        raise ValueError("Expected fresh CPU phase")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    {"capture": capture, "policy": select, "forecast": answer, "replay": replay}[stage](
        src, dest
    )


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:]))
