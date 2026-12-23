"""R9289. Recompute seven matched readers starting at the same attention states."""

import platform
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "6b6e2dccc039e847194c0561ad64848078dd55ae"
NAMES = ("measure", "score", "verify")
ARMS = ("shared", "off", "direct", "post", "concat", "postConcat", "folded")


def file(n, label):
    if n not in range(9289, 9292) or label != NAMES[n - 9289]:
        raise ValueError("Invalid reader cost stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocuscost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9289]), PINS[n])


def pack(x, index):
    if (
        x.shape != (2, 64, 4, 1024)
        or index.shape != (64, 4, 2)
        or not ((index >= 0) & (index < 4)).all()
    ):
        raise ValueError("Invalid paired states")
    ids = index.transpose(2, 0, 1).astype(np.int64) + np.arange(64)[None, :, None] * 4
    if not (np.bincount(ids.ravel(), minlength=256) == 2).all():
        raise ValueError("Expected two edges per prompt")
    state = np.empty((256, 1024), np.float32)
    state[ids] = x
    if not np.array_equal(state[ids], x):
        raise ValueError("Inconsistent repeated prompt")
    return state, ids


def schedule():
    rng = np.random.default_rng(928901)
    return np.stack([rng.permutation(7) for _ in range(24)])


def measure(block):
    import torch
    from rtm_repair_memodaygate_layer import GateMemory

    norm, mlp = block.post_attention_layernorm, block.mlp
    bank = focus.read(9267)
    heads = focus.read(9269)
    x = focus.read(9270)["x"]
    mem = GateMemory()
    signs = []
    for right in bank["right"]:
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        signs.append(mem.relation.to(torch.int8).clone())
    t = perf_counter_ns()
    state, ids = map(torch.from_numpy, pack(x, bank["index"]))
    pack_ns = perf_counter_ns() - t
    readers = []
    prep = np.empty(7, np.int64)
    for i, key in enumerate(
        ["shared", "shared", "direct", "post", "concat", "postConcat", "shared"]
    ):
        t = perf_counter_ns()
        loc, sd, w, b = [
            torch.from_numpy(heads[key + "_" + k]) for k in ("loc", "sd", "w", "bias")
        ]
        a = w / sd
        head = (a.float(), (b - (loc * a).sum(-1)).float())
        if i == 6:
            head += ((a @ mlp.down_proj.weight.double()).float(),)
        readers.append(head)
        prep[i] = perf_counter_ns() - t

    def size(items):
        return sum(x.numel() * x.element_size() for x in items)

    def dot(v, w):
        # One vector per language, with rows in alternating language order.
        return (
            (v.reshape(-1, 32, 2, 4, v.shape[-1]) * w[None, None, :, None])
            .sum(-1)
            .reshape(v.shape[:-1])
        )

    def run(arm, phase):
        a, b, *r = readers[arm]
        if arm in (2, 3, 4, 5):
            # Score each unique prompt once. A linear score of a mean
            # equals the mean of the two scores without their intercept.
            z = state
            if arm in (3, 5):
                z = z + mlp(norm(z))
            scores = dot(z, a[:, :1024])[ids]
            if arm in (4, 5):
                scores = scores + dot(z, a[:, 1024:])[ids].mean(0)
        else:
            pair = state[ids]
            mean = (pair[0] + pair[1]) * 0.5
            if arm == 1:
                scores = dot(mean + mlp(norm(mean)), a).expand(2, -1, -1)
            else:
                gate = mlp.act_fn(mlp.gate_proj(norm(mean)))
                hidden = gate * mlp.up_proj(norm(state))[ids]
                if arm == 0:
                    scores = dot(pair + mlp.down_proj(hidden), a)
                else:
                    scores = dot(pair, a) + dot(hidden, r[0])
        y = torch.where(signs[phase][..., None] > 0, scores[0], scores[1])
        y = (y.view(2, 32, 2, 4) + b[None, None, :, None]).reshape(2, 64, 4)
        return y, y > 0

    raw = {
        "order": schedule(),
        "wall": np.empty((24, 7), np.int64),
        "cpu": np.empty((24, 7), np.int64),
        "scores": np.empty((26, 7, 2, 64, 4), np.float32),
        "pred": np.empty((26, 7, 2, 64, 4), bool),
        "size": np.array([size(x) for x in readers]),
        "common": np.array([size([v]) for v in (state, ids, signs[0])]),
        "prep": prep,
        "packNs": np.asarray(pack_ns),
    }
    for _ in range(3):
        for arm in range(7):
            run(arm, 0)
    for j, row in enumerate(raw["order"]):
        for arm in row.tolist():
            t, c = perf_counter_ns(), process_time_ns()
            y, pred = run(arm, 0)
            raw["cpu"][j, arm] = process_time_ns() - c
            raw["wall"][j, arm] = perf_counter_ns() - t
            raw["scores"][j, arm] = y.numpy()
            raw["pred"][j, arm] = pred.numpy()
    for phase in (1, 2):
        for arm in range(7):
            y, pred = run(arm, phase)
            raw["scores"][23 + phase, arm] = y.numpy()
            raw["pred"][23 + phase, arm] = pred.numpy()
    return raw


def main(path, dest):
    import qwen35_checkpoint as q
    import torch

    out = dest / file(9289, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    model, _ = q.load_checkpoint(path)
    versions = [p._version for p in model.parameters()]
    with torch.inference_mode():
        raw = measure(model.model.language_model.layers[16])
    if versions != [p._version for p in model.parameters()]:
        raise ValueError("Model weights changed")
    io.save(
        out,
        {
            "run": 9289,
            "registration": REG,
            "sources": [PINS[n] for n in (9267, 9269, 9270)],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "threads": 4,
            "seed": 928901,
            "arms": ARMS,
            "layout": "24 randomized rounds of 512 decisions plus untimed perturbation and restoration. Wall, process CPU and setup in ns. Common packed states, addresses and one relation table in bytes. Size counts prepared coefficients only.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
