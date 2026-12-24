"""One-loop Dory CPU comparison. The remote worker receives only training labels."""

import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as c
import rtm_repair_memodaydory_focusfit as training
import torch
from rtm_repair_memodaydory_pair import FIT, measure, pack
from rtm_repair_memodaydory_read import params

ARMS = (
    "base",
    "directX",
    "directZ",
    "rtm",
    "strongX",
    "focusX",
    "focusZ",
    "focusRTM",
    "focusStrongX",
)
EXEC = (
    "base",
    "directX",
    "directZ",
    "rtm",
    "strongX",
    "directX",
    "directZ",
    "rtm",
    "strongX",
)
EXPECTED = {
    "registration": "4683bbc25e2015b28d6a9579307b50798c060dc8",
    "checkpoint": c.REV,
    "fit": FIT,
    "arms": list(ARMS),
    "training": "eff825af91a00cb84c52dff11a6b79fc9a6e8863a40f2c31933c394e8b31b83e",
    "questions": "32618f567526ab40cbb2b0e0f47ba4727580edec1f664319889c531aa400867e",
    "backend": "cpu",
    "threads": 6,
    "loops": 1,
    "order_seed": 976302,
}


def schedule():
    rng = np.random.default_rng(976302)
    return np.stack([rng.permutation(9) for _ in range(8)])


def weights(old, new):
    return [
        params(
            old if i < 5 else new, "directX" if name == "strongX" else name, 0, "cpu"
        )
        for i, name in enumerate(EXEC)
    ]


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only comparison")
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    for name, key in (
        ("focus", "training"),
        ("questions", "questions"),
        ("fit", "fit"),
    ):
        if io.sha(dest.parent / (name + ".npz")) != EXPECTED[key]:
            raise ValueError("Modified input: " + name)
    torch.set_num_threads(1)
    net = c.Dory.load(path, device="cpu")
    print("Training CPU-only", EXPECTED["training"], flush=True)
    result = training.train(net, path, dest)
    with np.load(result) as new, np.load(dest.parent / "fit.npz") as old:
        coefficients = weights(old, new)
    with np.load(dest.parent / "questions.npz") as panel:
        if panel.files != ["text"]:
            raise ValueError("Expected text only")
        tokens, marks = pack(path, panel["text"])
    print("Running CPU-only", tokens.shape, EXPECTED["questions"], flush=True)
    ctx = mp.get_context("fork")

    def launch(b, i, file):
        if file.exists():
            raise FileExistsError(file)
        child = ctx.Process(
            target=measure,
            args=(net, tokens[b], marks[b], EXEC[i], coefficients[i], file),
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Failed measurement {b}, {i} ({child.exitcode})")

    launch(0, 0, dest / "warm.npz")
    order = schedule()
    data = {k: np.empty((9, 8), np.int64) for k in ("ns", "peak", "baseline")}
    data["scores"] = np.empty((9, 8, 4, 2), np.float32)
    for b, choices in enumerate(order):
        for choice in choices:
            i = int(choice)
            file = dest / f"batch-{b}-{i}.npz"
            launch(b, i, file)
            with np.load(file) as f:
                for key, target in data.items():
                    target[i, b] = f[key]
            print(b, ARMS[i], round(data["ns"][i, b] / 1e9, 4), flush=True)
    if not np.isfinite(data["scores"]).all():
        raise ValueError("Nonfinite scores")
    io.save(
        dest / "panel.json",
        {**EXPECTED, "focusfit": io.sha(result), "torch": str(torch.__version__)},
        {**data, "order": order, "lengths": marks[:, :, 0].numpy() + 1},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
