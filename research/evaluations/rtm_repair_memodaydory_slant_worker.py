"""Out-of-support composition test with frozen Duet parameters, no targets."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_duet_capture import hidden, load_native
from rtm_repair_memodaydory_duet_fit import (
    SEEDS,
    Writer,
    expand,
    features,
    records,
    state_hash,
)
from rtm_repair_memodaydory_duet_native import forward, prepare

FROZEN = "5e3d2d68f87f16c7e64b6b35559bd225b7ccabab95b040adae9af1d77cc5cb6f"


def group(writer, v):
    h = writer.first(v).tanh()
    pooled = []
    for s in (-1, 1):
        mask = v[..., 0:1] == s
        n = mask.sum(-2)
        if (n == 0).any():
            raise ValueError("Missing bit group")
        pooled.append((mask * h).sum(-2) / n)
    return 4 * writer.last((pooled[0] + pooled[1]) / 2).tanh() * v[..., 0, 6:7]


def direct(x, obs):
    # Evaluate only hypotheses supported by this isolated intervention.
    g = {(u, s): v for u, s, v in obs}
    votes = []
    for j in range(4):
        for p in (0, 1):
            if all(
                (v ^ g[u, 1]) == (p ^ ((u >> j) & 1))
                for (u, s), v in g.items()
                if s == 0 and (u, 1) in g
            ):
                votes.append(g[x, 0] ^ p ^ ((x >> j) & 1))
    return sum(votes) / len(votes)


def bits(x, prob):
    if x.shape != (1024,) or not np.isfinite(x).all():
        raise ValueError("Bad forecasts")
    if prob:
        decision = x > 0.5
        defer = (x >= 0.25) & (x <= 0.75)
    else:
        decision = x > 0
        defer = np.abs(x) <= np.log(3.0)

    def binary(mask):
        return "".join("1" if v else "0" for v in mask)

    return {"bits": binary(decision), "defer": binary(defer)}


def frozen(raw, seed, arm):
    prefix = f"{seed}_{arm}_"
    writer = Writer()
    writer.load_state_dict(
        {k: torch.from_numpy(raw[prefix + k]) for k in writer.state_dict()}
    )
    return writer.eval(), torch.from_numpy(raw[prefix + "read"])


@torch.no_grad()
def evaluate(data, rows, raw, seed):
    writer, w = frozen(raw, seed, "chosen")
    result = {}
    hashes = {}
    # The second fork is all ones here. The Duet replay helper uses
    # 'orthogonal' as its index-1 accessor. No third fork is present.
    for arm, mode in (
        ("raw", "chosen"),
        ("balanced", "chosen"),
        ("edited", "edited"),
        ("withdrawn", "withdrawn"),
        ("restored", "restored"),
        ("reverse", "chosen"),
        ("irrelevant", "orthogonal"),
        ("rawIrrelevant", "orthogonal"),
    ):
        feat = features(rows, mode)
        delta = writer(feat) if arm.startswith("raw") else group(writer, feat)
        if arm == "reverse":
            delta = -delta
        pred = forward(data, delta.repeat_interleave(2, dim=0), w)
        diff = pred["score"] - pred["plain"]
        if mode == "withdrawn":
            if torch.count_nonzero(delta) or diff.abs().max() > 1e-8:
                raise ValueError("Withdrawal moved state")
            diff.zero_()
        result[arm] = diff.numpy()
        if arm == "balanced":
            result["folded"] = (pred["folded"] - pred["plain"]).numpy()
            result["plain"] = pred["plain"].numpy()
        if arm in ("balanced", "restored"):
            hashes[arm] = state_hash(pred["after"])
        del pred

    writer, w = frozen(raw, seed, "memory")
    v = features(rows, "chosen")
    result["memory"] = (writer(v) @ w).repeat_interleave(2).numpy()
    result["memoryBalanced"] = (group(writer, v) @ w).repeat_interleave(2).numpy()
    for name, mode in (("posterior", "chosen"), ("prior", "orthogonal")):
        result[name] = np.repeat([direct(r["x"], records(r, mode)) for r in rows], 2)
    forecasts = {
        arm: bits(x, arm in ("posterior", "prior")) for arm, x in result.items()
    }
    return forecasts, {**result, **{"hash_" + k: v for k, v in hashes.items()}}


@torch.no_grad()
def run(src, dest):
    from tokenizers import Tokenizer

    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or (src / "targets.json").exists()
        or any(
            (dest / n).exists() for n in ("trace.npz", "trace.json", "predictions.json")
        )
    ):
        raise ValueError("Expected fresh CPU job")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(6)
    path = dest.parent / "checkpoint"
    raw = io.load(dest.parent / "duet-966d44f98" / "trace.json", FROZEN)
    prompts = json.loads((src / "prompts.json").read_text())
    rows = json.loads((src / "history.json").read_text())
    if len(prompts) != 64 or len(set(prompts)) != 64 or len(rows) != 512:
        raise ValueError("Unexpected panel")
    net = load_native(path, prefill=True)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    ids = [[1] + tokenizer.encode(s, add_special_tokens=False).ids for s in prompts]
    states = []
    for i in range(0, len(ids), 8):
        states.append(hidden(net, ids[i : i + 8])[0])
        print("completed batch", i // 8, flush=True)
    del net
    torch.set_num_threads(1)
    h = torch.cat(states)
    net = load_native(path, prefill=False)
    data = prepare(net, h, {k: torch.from_numpy(raw[k]) for k in ("rows", "scale")})
    del net
    data = {
        k: (expand(v.double()) if k in ("x", "z") else v.double())
        for k, v in data.items()
    }
    archive = {"states": h.numpy()}
    predictions = {}
    for seed in SEEDS:
        pred, detail = evaluate(data, rows, raw, seed)
        predictions[str(seed)] = pred
        archive.update({f"{seed}_{k}": v for k, v in detail.items()})
        print("completed forecasts", seed, flush=True)
    io.save(
        dest / "trace.json",
        {
            "frozen": FROZEN,
            "history": io.sha(src / "history.json"),
            "prompts": io.sha(src / "prompts.json"),
            "timed": False,
        },
        archive,
    )
    with (dest / "predictions.json").open("x") as f:
        json.dump(predictions, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
