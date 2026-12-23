"""R9172. Fold the last value projection into the binary decision head."""

import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayquerysign_data as source
from rtm_prefix_locks import PINS

REG = "7de53831c0f44b9e2d8bbccee52907ff9639d63e"
NAMES = ("measure", "score", "verify")
ARMS = (
    "query",
    "queryFold",
    "direct17",
    "direct17Fold",
    "erased",
    "erasedFold",
    "direct16",
)


def file(n, label):
    if n not in range(9172, 9175) or label != NAMES[n - 9172]:
        raise ValueError("Unknown folded reader experiment")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfoldcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9172]), PINS[n])


def schedule():
    rng = np.random.default_rng(917201)
    order = rng.permutation(32)
    arms = np.empty((32, 7, 7), int)
    for i in order:
        base = rng.permutation(7)
        arms[i] = np.stack([np.roll(base, j) for j in range(7)])
    return order, arms


def reader(block, fit, arm):
    import torch

    name = ("internal", "y", "internal", "x")[arm // 2]
    loc, sd, weights, bias = [
        torch.from_numpy(fit[name + "_" + k]).double()
        for k in ("loc", "sd", "w", "bias")
    ]
    w = weights / sd
    b = bias - (loc * w).sum(-1)
    if arm % 2:
        proj = block.mlp.down_proj
        if proj.bias is not None or proj.weight.shape != (1024, 3584):
            raise ValueError("Expected Qwen bias-free down projection")
        return w, b, w @ proj.weight.double()
    return w, b


def decide(block, head, x, a, sign, lang, arm):
    w, b, *reduced = head
    if arm == 6:
        state = x
    else:
        v = x + (a * sign[:, None] if arm < 2 else a)
        norm = block.post_attention_layernorm(v)
        mlp = block.mlp
        if reduced:
            z = mlp.act_fn(mlp.gate_proj(norm)) * mlp.up_proj(norm)
            state = v
        else:
            state = v + mlp(norm)
    score = (state.double() * w[lang]).sum(-1) + b[lang]
    if reduced:
        score = score + (z.double() * reduced[0][lang]).sum(-1)
    if arm in (2, 3, 6):
        score = sign * score
    return score, score > 0


def capture(block, fit, bank, raw):
    import torch
    from rtm_repair_memodayquerysign_train import QueryMemory

    x, a = [torch.from_numpy(raw[k]).reshape(32, 8, -1) for k in ("x", "a")]
    if (
        x.shape != (32, 8, 1024)
        or a.shape != x.shape
        or x.dtype != torch.float32
        or a.dtype != x.dtype
    ):
        raise ValueError("Wrong input states")
    order, arms = schedule()
    ticks = np.empty((32, 7, 7, 2, 2), np.int64)
    measured = np.empty((32, 7, 7, 8))
    scores = np.empty((3, 7, 2, 64, 4))
    prep = np.empty(7, np.int64)
    retained = np.empty(7, np.int64)
    cache = np.empty(7, np.int64)

    def size(h):
        return sum(t.numel() * t.element_size() for t in h)

    heads = []
    for arm in range(7):
        start = perf_counter_ns()
        head = reader(block, fit, arm)
        prep[arm] = perf_counter_ns() - start
        heads.append(head)
        retained[arm] = size(head)
        cache[arm] = size([x] if arm == 6 else [x, a])
    lang = torch.arange(2).repeat_interleave(4)
    mem = QueryMemory()
    for phase, right in enumerate(bank["right"]):
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        signs = mem.relation.reshape(2, 32, 2).repeat_interleave(4, dim=-1)
        for i in range(32):
            for arm in range(7):
                for tenant in (0, 1):
                    score, _ = decide(
                        block, heads[arm], x[i], a[i], signs[tenant, i], lang, arm
                    )
                    scores[phase, arm, tenant, 2 * i : 2 * i + 2] = (
                        score.numpy().reshape(2, 4)
                    )
        if phase:
            continue
        # All arms have been warmed up on the same policies. Same pointer
        # boundary for each call. Time only the terminal classification path.
        for i in order.tolist():
            xi, ai, si = x[i], a[i], signs[0, i]
            for rep, seq in enumerate(arms[i].tolist()):
                for arm in seq:
                    w, c = perf_counter_ns(), process_time_ns()
                    result = decide(block, heads[arm], xi, ai, si, lang, arm)
                    d, v = process_time_ns(), perf_counter_ns()
                    ticks[i, arm, rep] = [[w, v], [c, d]]
                    if not torch.equal(result[0] > 0, result[1]):
                        raise ValueError("Action mismatch")
                    measured[i, arm, rep] = result[0].numpy()
                    del result
    return {
        "scores": scores,
        "measured": measured,
        "order": order,
        "arms": arms,
        "ticks": ticks,
        "prep": prep,
        "cache": cache,
        "retained": retained,
    }


def measure(checkpoint):
    import qwen35_checkpoint as q
    import torch

    torch.set_num_threads(1)
    net, _ = q.load_checkpoint(checkpoint)
    versions = [v._version for v in net.parameters()]
    with torch.no_grad():
        out = capture(
            net.model.language_model.layers[16],
            source.read(9157),
            source.read(9155),
            source.read(9158),
        )
    if versions != [v._version for v in net.parameters()] or any(
        not np.isfinite(x).all() for x in out.values()
    ):
        raise ValueError("Nonfinite output or model changed")
    return {
        "run": 9172,
        "registration": REG,
        "sources": [PINS[n] for n in (9155, 9157, 9158)],
        "revision": q.REVISION,
        "torch": str(torch.__version__),
        "threads": 1,
        "device": "cpu",
        "seed": 917201,
        "arms": ARMS,
        "layout": "Compute through the original last-token MLP from retained x and attention a, or precompose its down projection with each double readout. Clean, damaged and restored evidence, two institutions. Time only the first institution on clean data. Marks per policy, arm, repeat, wall/CPU, start/end ns. Separate preparation ns and logical bytes of cached activations and retained heads, excluding shared relations and model.",
    }, out


if __name__ == "__main__":
    checkpoint, dest = map(Path, sys.argv[1:])
    out = dest / file(9172, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(checkpoint))
