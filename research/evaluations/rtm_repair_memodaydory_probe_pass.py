"""Blind eight-batch Dory pass. No target calls, target keys or timing claims."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_eval as prior
import rtm_repair_memodaydory_toggle_run as tok
import torch
from rtm_repair_memodaydory_cohort_fit import HEADS, read
from rtm_repair_memodaydory_probe_legacy import legacy
from rtm_repair_memodaydory_probe_model import Audit
from rtm_repair_memodaydory_probe_signal import _shrink, _unit, propose

REG = "d310eacf6238507ed28fb2ce2a7ff3dd20a7db61"
QUESTIONS = "356c81d912879d7faba258c3e251c1206aec072e6353c90ac3917a6a1764fe70"
PARAMS = "2b563a44edc3ec4e78347fa20f888b9141f78304d491764714758b7098a530c4"
LAYERS = (25, 27, 31, 42)
BRANCHES = {
    "write": "positive",
    "reverse": "reverse",
    "erase": "erase",
    "reapply": "reapply",
}
ARMS = (
    *BRANCHES,
    "full",
    "legacy",
    "average",
    "proxy",
    "vote",
    *(f"{j}{kind}" for j in LAYERS for kind in ("individual", "pair")),
    "virtual",
    "joint",
    "output",
    "history",
    "recent",
    "yes",
    "no",
)


def expected():
    return {
        "registration": REG,
        "questions": QUESTIONS,
        "heads": PARAMS,
        "arms": list(ARMS),
        "checkpoint": tok.core.REV,
        "legacyWeights": prior.bridge.WEIGHT,
        "legacyParams": prior.PARAMS,
        "readSites": list(LAYERS),
        "backend": "cpu",
        "runtime": "PackedLast",
        "threads": 6,
        "dtype": "float32",
        "chunk": 2,
        "loops": 1,
        "sharedPrefix": True,
        "timedComparison": False,
    }


def archives(folder):
    def fetch(name, digest):
        p = folder / (name + ".npz")
        if io.sha(p) != digest:
            raise ValueError("Mismatched " + name)
        with np.load(p, allow_pickle=False) as f:
            return dict(f)

    panel = fetch("questions", QUESTIONS)
    h, t = panel["history"], panel["text"]
    if (
        set(panel) != {"history", "text"}
        or h.shape != (8, 4, 2, 2)
        or h.dtype != np.int8
        or not np.isin(h, (-1, 1)).all()
        or t.dtype.kind != "U"
        or t.shape != (32, 3)
    ):
        raise ValueError("Expected history-only evidence")
    return panel, fetch("heads", PARAMS), prior.weights(folder)


def prepare(path, text):
    from tokenizers import Tokenizer

    for name, digest in tok.core.HASHES.items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Changed model files")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokens, markers = tok.pack(path, text)
    tok.check_choice(path, tokens, markers)
    flat = tokens.reshape(64, -1), markers.reshape(64, 3)
    spans = tok.locate(tokenizer, text, *flat)
    tok.verify(tokenizer, text, *flat, spans)
    groups = spans.reshape(8, 8, 2, 2)
    return [tok.select(tokens[b], markers[b], groups[b]) for b in range(8)]


def decide(states, signal, old, history, params):
    """All predicted outcomes are written on the worker before target acquisition."""

    def late(x):
        return _unit(x.astype(float)) @ params["individual"][2]

    bits = {k: late(states[tag]) > 0 for k, tag in BRANCHES.items()}
    bits["full"] = states["margin"] > 0
    bits["legacy"] = states["legacyMargin"] > 0
    for k in ("average", "proxy", "vote"):
        margin = states["margin"]
        bits[k] = np.where(old[k] != 0, margin + old[k], margin) > 0
    for i, j in enumerate(LAYERS):
        scores = read(states[f"h{j}"][None], {k: params[k][i] for k in HEADS})
        bits[f"{j}individual"] = scores["individual"][0] > 0
        bits[f"{j}pair"] = scores["pair"][0]
    base = late(states["h31"])
    bits.update(
        virtual=late(states["h31"].astype(float) + states["delta"].astype(float)) > 0,
        joint=signal["u"] + signal["message"] > 0,
        output=_shrink(base, params["scales"][2, 0]) + signal["message"] > 0,
        history=np.where(signal["a"] == 0, base, signal["a"]) > 0,
        recent=history[:, -1].reshape(8) > 0,
        yes=np.ones(8, dtype=bool),
        no=np.zeros(8, dtype=bool),
    )
    if set(bits) != set(ARMS):
        raise ValueError("Missing comparator")
    return np.stack([bits[k] for k in ARMS])


@torch.no_grad()
def run(net, ids, loc, history, params, heads):
    signal = {}
    old = {}

    def writer(a, b):
        signal.update(propose(a.numpy(), b.numpy(), history, params))
        return torch.from_numpy(signal["delta"])

    def previous(h):
        result = legacy(h, heads)
        old.update({k: v.numpy() for k, v in result.items()})
        return result["delta"]

    raw = net.audit(ids, loc, writer, previous)
    states = {k: v.numpy() for k, v in raw.items()}
    bits = decide(states, signal, old, history, params)
    record = {
        **states,
        **{k: v for k, v in signal.items() if k != "delta"},
        **{"old_" + k: v for k, v in old.items() if k != "delta"},
        "bits": bits,
        "lengths": loc[:, 0].numpy() + 1,
    }
    if not all(np.isfinite(v).all() for v in record.values()):
        raise ArithmeticError("Nonfinite endpoint")
    return record


def collect(checkpoint, dest, preflight=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise ValueError("Expected CPU only and empty destination")
    torch.set_num_threads(1)
    panel, params, heads = archives(dest.parent)
    batches = prepare(checkpoint, panel["text"])
    print("physical inputs verified", tok.core.REV, flush=True)
    if preflight:
        return
    net = Audit.load(checkpoint, chunk=2)
    torch.set_num_threads(6)
    rows = []
    for b, batch in enumerate(batches):
        record = run(net, *batch, panel["history"][b], params, heads)
        rows.append(record)
        print("completed batch", b, flush=True)
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    io.save(dest / "pass.json", {**expected(), "torch": str(torch.__version__)}, data)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--preflight"]):
        raise ValueError("Expected checkpoint and destination")
    collect(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
