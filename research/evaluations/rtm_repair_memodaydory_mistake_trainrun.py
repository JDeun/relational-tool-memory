"""CPU-only extraction of Dory training features from unlabeled text pairs."""

import hashlib
import multiprocessing as mp
import os
import resource
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss

REG = "db514a2a152e19db47778d2baf1ddfccb2740a78"
FIELDS = ("x", "z", "pre", "late", "base", "norm")
TIMING = ("ns", "peak", "baseline")


def expected(digest):
    return {
        "registration": REG,
        "source": digest,
        "threads": 6,
        "backend": "cpu",
        "loops": 1,
        "checkpoint": core.REV,
    }


def gradients(net, ids, marks):
    """Read both local derivatives and the original writer budget in one pass."""
    pos = core.positions(marks)
    x = net.encode(ids).detach()
    endpoint = x[pos[:2]]
    norm = endpoint.norm(dim=-1)
    dx = torch.zeros_like(endpoint, requires_grad=True)
    dz = torch.zeros_like(endpoint, requires_grad=True)

    def after(state):
        return core.shifted(state, pos, dz)

    z = net.finish(x, 1, core.shifted(x, pos, dx), after)
    base = core.margin(net, z, pos)
    pre, late = torch.autograd.grad(base.sum(), (dx, dz))
    values = (
        core.features(x, pos),
        core.features(z.detach(), pos),
        pre,
        late,
        base,
        norm,
    )
    return {k: v.detach().cpu().numpy() for k, v in zip(FIELDS, values, strict=True)}


def work(net, tokens, marks, file):
    torch.set_num_threads(6)
    baseline = rss()
    tick = perf_counter_ns()
    values = gradients(net, tokens, marks)
    elapsed = perf_counter_ns() - tick
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    with file.open("xb") as output:
        np.savez(output, **values, ns=elapsed, peak=peak, baseline=baseline)


def _read(file):
    with np.load(file, allow_pickle=False) as capture:
        part = dict(capture)
    for key, width in zip(FIELDS, (6145, 6145, 3072, 3072, 0, 0), strict=True):
        x = part[key]
        shape = (4, width) if width else (4,)
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid gradient capture for {key}")
    if (part["norm"] <= 0).any():
        raise ValueError("Expected positive answer-state norms")
    for key in TIMING:
        x = part[key]
        if x.shape != () or x.dtype != np.int64 or x <= 0:
            raise ValueError(f"Invalid {key} capture")
    if part["peak"] < part["baseline"]:
        raise ValueError("Invalid RSS peak")
    return part


def main(path, dest, digest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Expected CPU-only worker")
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    source = (dest.parent / "train.npz").read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("Unexpected training text digest")
    with np.load(BytesIO(source), allow_pickle=False) as archive:
        if archive.files != ["text"]:
            raise ValueError("Expected training text only")
        text = archive["text"]
    if text.shape != (32, 3) or text.dtype.kind != "U" or (text == "").any():
        raise ValueError("Expected 32 question and report triples")

    torch.set_num_threads(1)
    tokens, marks = pack(path, text)
    tokens = tokens.reshape(16, 4, -1)
    marks = marks.reshape(16, 4, 3)
    lengths = marks[:, :, 0].numpy() + 1
    print("Training features CPU-only", tokens.shape, digest, flush=True)
    net = core.Dory.load(path, device="cpu")
    ctx = mp.get_context("fork")
    parts = []
    for i in range(16):
        file = dest / f"part-{i}.npz"
        batch = tokens[i, :, : int(lengths[i].max())].contiguous()
        child = ctx.Process(target=work, args=(net, batch, marks[i], file))
        child.start()
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(
                f"Training batch {i} failed with exit code {child.exitcode}"
            )
        part = _read(file)
        parts.append(part)
        print("train", i, round(part["ns"].item() / 1e9, 3), flush=True)

    raw = {k: np.concatenate([part[k] for part in parts]) for k in FIELDS}
    raw.update({k: np.stack([part[k] for part in parts]) for k in TIMING})
    raw["lengths"] = lengths.reshape(64)
    io.save(
        dest / "train.json", {**expected(digest), "torch": str(torch.__version__)}, raw
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Expected model_path out_folder training_text_sha256")
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
