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


def schedule(seed=928901, count=7):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(count) for _ in range(24)])


def project(down, hidden, arm):
    """Return the full transform and its first physical input for diagnostics."""
    if arm == 0:
        return down(hidden), hidden
    if arm not in (7, 8):
        raise ValueError("Invalid down projection mode")
    flat = hidden.contiguous().view(-1, hidden.shape[-1])
    if arm == 7:
        return down(flat).view(*hidden.shape[:-1], -1), flat
    import torch

    first, second = flat.chunk(2, dim=0)
    return torch.cat((down(first), down(second)), dim=0).view(
        *hidden.shape[:-1], -1
    ), first


def describe(v):
    pad = (0,) * (4 - v.ndim)
    return [(*pad, *v.shape), (*pad, *v.stride())]


def measure(block, seed=928901, count=7, meter=None):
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
    prep = np.empty(count, np.int64)
    for i, key in enumerate(
        ["shared", "shared", "direct", "post", "concat", "postConcat", "shared"]
        + ["shared"] * (count - 7)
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

    if meter is not None:
        block.cuda()
        signs = [v.cuda() for v in signs]
        state, ids = state.cuda(), ids.cuda()
        readers = [tuple(v.cuda() for v in head) for head in readers]
        torch.cuda.synchronize()

    def size(items):
        return sum(x.numel() * x.element_size() for x in items)

    def dot(v, w):
        # One vector per language, with rows in alternating language order.
        return (
            (v.reshape(-1, 32, 2, 4, v.shape[-1]) * w[None, None, :, None])
            .sum(-1)
            .reshape(v.shape[:-1])
        )

    def run(arm, phase, diagnostic=False):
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
                if arm in (0, 7, 8):
                    out, first = project(mlp.down_proj, hidden, arm)
                    result = pair + out
                    if diagnostic:
                        return result.cpu().numpy(), [describe(hidden), describe(first)]
                    scores = dot(result, a)
                else:
                    scores = dot(pair, a) + dot(hidden, r[0])
        y = torch.where(signs[phase][..., None] > 0, scores[0], scores[1])
        y = (y.view(2, 32, 2, 4) + b[None, None, :, None]).reshape(2, 64, 4)
        return y, y > 0

    raw = {
        "order": schedule(seed, count),
        "wall": np.empty((24, count), np.int64),
        "cpu": np.empty((24, count), np.int64),
        "scores": np.empty((26, count, 2, 64, 4), np.float32),
        "pred": np.empty((26, count, 2, 64, 4), bool),
        "size": np.array([size(x) for x in readers]),
        "common": np.array([size([v]) for v in (state, ids, signs[0])]),
        "prep": prep,
        "packNs": np.asarray(pack_ns),
    }
    if meter is not None:
        return meter(run, raw)
    for _ in range(3):
        for arm in range(count):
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
        for arm in range(count):
            y, pred = run(arm, phase)
            raw["scores"][23 + phase, arm] = y.numpy()
            raw["pred"][23 + phase, arm] = pred.numpy()
    if count == 9:
        states, layout = zip(*(run(i, 0, True) for i in (0, 7, 8)), strict=True)
        raw["states"] = np.stack(states)
        raw["layout"] = np.asarray(layout, np.int64)
    return raw


def capture(path, dest, output, stage, registration, arms, seed):
    import qwen35_checkpoint as q
    import torch

    out = dest / output.name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    model, _ = q.load_checkpoint(path)
    versions = [p._version for p in model.parameters()]
    with torch.inference_mode():
        raw = measure(model.model.language_model.layers[16], seed, len(arms))
    if versions != [p._version for p in model.parameters()]:
        raise ValueError("Model weights changed")
    io.save(
        out,
        {
            "run": stage,
            "registration": registration,
            "sources": [PINS[n] for n in (9267, 9269, 9270)],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "threads": 4,
            "seed": seed,
            "arms": arms,
            "layout": "24 randomized rounds of 512 decisions plus untimed perturbation and restoration. Wall, process CPU and setup in ns. Common packed states, addresses and one relation table in bytes. Size counts prepared coefficients only.",
        },
        raw,
    )


def main(path, dest):
    capture(path, dest, file(9289, "measure"), 9289, REG, ARMS, 928901)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
