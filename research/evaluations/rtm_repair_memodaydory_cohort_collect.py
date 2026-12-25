"""Passive Dory endpoints on three archived, text-only training panels."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_divide_run as divide
import rtm_repair_memodaydory_repeat_run as repeat
import rtm_repair_memodaydory_slope_run as train
import rtm_repair_memodaydory_toggle_run as toggle
import torch
from rtm_repair_memodaydory_site_model import Sites

REG = "2a59b7b3fb9b59de293b6afdabdc275202f01d98"
LAYERS = (1, 16, 20, 22, 25, 27, 31, 42)
QUESTIONS = {
    "toggle": toggle.QUESTIONS,
    "repeat": repeat.QUESTIONS,
    "divide": divide.QUESTIONS,
}
FIELDS = ("lengths", "briefLengths", "states", "margin")


def expected():
    return {
        "registration": REG,
        "checkpoint": toggle.core.REV,
        "questions": QUESTIONS.copy(),
        "panels": list(QUESTIONS),
        "trainingOnly": True,
        "backend": "cpu",
        "runtime": "PackedLast",
        "threads": 6,
        "dtype": "float32",
        "loops": 1,
        "chunk": 2,
        "layers": list(LAYERS),
        "margin": "Yes minus No",
    }


def text_only(path, digest):
    if io.sha(path) != digest:
        raise ValueError("Changed panel")
    with np.load(path, allow_pickle=False) as f:
        if f.files != ["text"]:
            raise ValueError("Require only text")
        text = f["text"]
        if text.shape != (32, 3) or text.dtype.kind != "U":
            raise ValueError("Expected 32 question and report triples")
        return text


def batches(path, tokenizer, text):
    """Match the three original runs, without the later proximity quota."""
    records = [
        [tuple(map(str, line)) for line in block] for block in text.reshape(8, 4, 3)
    ]
    normalized = np.asarray(
        [(toggle.normalize(str(q)), str(a), str(b)) for q, a, b in text]
    )
    numeric = (text[:, 0] != normalized[:, 0]).reshape(8, 4)
    shared = np.stack([toggle.equal.match(block).numpy() for block in records])
    flags = np.stack([toggle.signal(block).numpy() for block in records])
    if (
        numeric.sum() != 16
        or shared.sum() != 4
        or flags.sum() != 24
        or not np.array_equal((~flags) & numeric, shared)
    ):
        raise ValueError("Wrong observation counts")

    def encode(data):
        tok, marks = toggle.pack(path, data)
        position = toggle.check_choice(path, tok, marks)
        flat = tok.reshape(64, -1), marks.reshape(64, 3)
        spans = toggle.locate(tokenizer, data, *flat).reshape(8, 8, 2, 2)
        toggle.verify(tokenizer, data, *flat, spans.reshape(64, 2, 2))
        return tok, marks, position, spans

    tok, marks, position, spans = encode(text)
    new, loc, point, body = encode(normalized)
    if not torch.equal(body, spans) or not np.array_equal(point, position):
        raise ValueError("Normalization moved report or choice")
    for i, block in enumerate(records):
        ids, pts, raw = train.compact(tokenizer, tok[i], marks[i], spans[i], block)
        if not torch.equal(raw, loc[i]):
            raise ValueError("Changed normalized token lengths")
        base, end = toggle.select(new[i], loc[i], spans[i])
        brief, expected_pts = toggle.brief.augment(tokenizer, block, base, end)
        toggle.brief.verify(tokenizer, block, ids, pts)
        if (
            not torch.equal(brief, ids)
            or not torch.equal(expected_pts, pts)
            or not torch.equal(pts[:, 1:], end[:, 1:])
        ):
            raise ValueError("Changed isolated prompt")
        changed = torch.from_numpy(numeric[i].repeat(2))
        if (
            not torch.equal(pts[:, 0] < end[:, 0], changed)
            or not torch.equal(pts[~changed], end[~changed])
            or (end[:, 0] >= raw[:, 0]).any()
        ):
            raise ValueError("Unexpected token budget")
        yield ids, pts, raw


@torch.no_grad()
def capture(net, ids, loc, marks, width=3072):
    margin, trace = net.sites(ids, loc, LAYERS)
    data = {
        "lengths": marks[:, 0].numpy() + 1,
        "briefLengths": loc[:, 0].numpy() + 1,
        "states": torch.stack([trace[j] for j in LAYERS]).numpy(),
        "margin": margin.numpy(),
    }
    for key in ("lengths", "briefLengths"):
        v = data[key]
        if v.shape != (8,) or v.dtype != np.int64 or (v <= 0).any():
            raise ValueError("Invalid lengths")
    for key, shape in (("states", (len(LAYERS), 8, width)), ("margin", (8,))):
        v = data[key]
        if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Invalid endpoint")
    return data


def collect(path, dest, preflight=False):
    from tokenizers import Tokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and empty output required")
    torch.set_num_threads(1)
    for name, digest in toggle.core.HASHES.items():
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed checkpoint file {name}")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    panels = [
        list(batches(path, tokenizer, text_only(dest.parent / (name + ".npz"), digest)))
        for name, digest in QUESTIONS.items()
    ]
    if any(len(panel) != 8 for panel in panels):
        raise ValueError("Expected eight physical batches per panel")
    print("physical inputs verified", toggle.core.REV, flush=True)
    if preflight:
        return
    net = Sites.load(path, chunk=2)
    torch.set_num_threads(6)
    results = []
    for i, panel in enumerate(panels):
        rows = []
        for b, batch in enumerate(panel):
            rows.append(capture(net, *batch))
            print("completed batch", i, b, flush=True)
        results.append({k: np.stack([row[k] for row in rows]) for k in FIELDS})
    io.save(
        dest / "cohort.json",
        {**expected(), "torch": str(torch.__version__)},
        {k: np.stack([item[k] for item in results]) for k in FIELDS},
    )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expect checkpoint and output, optionally --preflight")
    collect(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
