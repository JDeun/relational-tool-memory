"""R9149. Four independent CPU executions, two institutions per input batch."""

import platform
import resource
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypairedloss_data as source
from rtm_prefix_locks import PINS

REG = "0ec5c3aa550d2db0294ac7195feb15d3caffa338"
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9149, 9152) or label != NAMES[n - 9149]:
        raise ValueError("Unknown paired speed measurement")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypaircost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9149]), PINS[n])


def schedule():
    rng = np.random.default_rng(914901)
    order = np.array(list(permutations(range(4))))
    # Each cyclic orbit places every path in every position once.
    extra = np.stack(
        [np.roll(p, i) for p in ((0, 1, 2, 3), (0, 2, 3, 1)) for i in range(4)]
    )
    return np.column_stack(
        [rng.permutation(32), rng.permutation(np.vstack([order, extra]))]
    )


class Halt(Exception):
    """End after the required shared blocks."""


def prepare(obs):
    import torch
    from rtm_repair_memodayreflect_qwen import Reflect

    def head(name):
        return tuple(
            torch.from_numpy(obs[name + "_" + k]) for k in ("loc", "sd", "w", "bias")
        )

    def size(seq):
        return sum(x.numel() * x.element_size() for x in seq)

    start = perf_counter_ns()
    mem = Reflect(obs)
    internal = head("internal")
    direct16, direct17 = head("f16"), head("f17")
    before = perf_counter_ns()
    mem.update(torch.from_numpy(obs["left"]), torch.from_numpy(obs["right"][0]))
    after = perf_counter_ns()
    shared = size((mem.first, mem.second, mem.relation))
    sizes = [
        size(mem.buffers()) + size(internal),
        shared + size(direct16),
        size(internal),
        shared + size(direct17),
    ]
    return (
        (mem, internal, direct16, direct17),
        np.array(sizes),
        np.array([start, before, after]),
    )


def run(net, tok, obs, models, i, arm):
    import torch
    from rtm_repair_memodayreflect_train import batch

    mem, internal, direct16, direct17 = models
    lines, slots = batch(tok, obs["questions"], obs["reports"], i)
    lang = slots % 2
    width = max(map(len, lines))
    ids = torch.tensor([line + [line[-1]] * (width - len(line)) for line in lines])
    row = torch.arange(len(lines))
    col = torch.tensor([len(line) - 1 for line in lines])
    blocks = net.model.language_model.layers
    result = []
    cutoff = (16, 16, 17, 17)[arm]

    def read(h, head):
        loc, sd, w, b = head
        return (((h.double() - loc[lang]) / sd[lang]) * w[lang]).sum(-1) + b[lang]

    def stop(module, args, kwargs):
        if arm == 0:
            result.append(
                (args[0], dict(kwargs, past_key_values=None, use_cache=False))
            )
        else:
            result.append(args[0][row, col])
        raise Halt

    with blocks[cutoff].register_forward_pre_hook(stop, with_kwargs=True):
        try:
            net(input_ids=ids, use_cache=True, logits_to_keep=1)
        except Halt:
            pass
    if len(result) != 1:
        raise ValueError("Expected one shared forward")
    copied = 0
    visits = cutoff
    if arm == 0:
        h, kwargs = result[0]
        signs = mem.relation[:, slots]
        if not torch.all(signs == signs[:, :1]) or not torch.all(signs[0] == -signs[1]):
            raise ValueError(
                "A paired batch must share one policy with opposite directions"
            )
        negative = int(signs[0, 0] > 0)
        changed = h.clone()
        copied = changed.numel() * changed.element_size()
        changed[row, col] = mem(h[row, col], slots, negative)
        logits = [None, None]
        for tenant in (0, 1):
            hidden = changed if tenant == negative else h
            y = blocks[16](hidden, **kwargs)[row, col]
            logits[tenant] = read(y, internal)
            visits += 1
        scores = torch.stack(logits)
    elif arm == 2:
        scores = read(result[0], internal)[None].expand(2, -1)
    else:
        base = read(result[0], direct16 if arm == 1 else direct17)
        scores = mem.relation[:, slots] * base
    return scores, scores > 0, ids.numel(), visits, copied


def measure(path):
    import qwen35_checkpoint as q
    import torch

    torch.set_num_threads(4)
    obs = source.read(9144)
    start = perf_counter_ns()
    net, tok = q.load_checkpoint(path)
    load = perf_counter_ns() - start
    versions = [p._version for p in net.parameters()]
    models, storage, setup = prepare(obs)
    order = schedule()
    ticks = np.empty((32, 4, 2, 2), np.int64)
    scores = np.empty((32, 4, 2, 2, 4), float)
    tokens = np.empty((32, 4), int)
    blocks = np.empty_like(tokens)
    copied = np.empty_like(tokens)
    with torch.no_grad():
        for arm in range(4):
            run(net, tok, obs, models, 0, arm)
        print("Warm-up complete", flush=True)
        begin = perf_counter_ns()
        for pos, item in enumerate(order):
            i, *arms = item.tolist()
            for arm in arms:
                w, c = perf_counter_ns(), process_time_ns()
                result = run(net, tok, obs, models, i, arm)
                d, v = process_time_ns(), perf_counter_ns()
                ticks[i, arm] = [[w, v], [c, d]]
                value, answer, tokens[i, arm], blocks[i, arm], copied[i, arm] = result
                if not torch.equal(value > 0, answer):
                    raise ValueError("Decision changed")
                scores[i, arm] = value.numpy().reshape(2, 2, 4)
                del result, value, answer
            if pos % 2 == 1:
                print(
                    "Policies",
                    pos + 1,
                    "of 32, seconds",
                    round((perf_counter_ns() - begin) / 1e9, 2),
                    flush=True,
                )
    if (
        versions != [p._version for p in net.parameters()]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid measurement")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    return {
        "run": 9149,
        "registration": REG,
        "sources": [PINS[9144]],
        "revision": q.REVISION,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "system": platform.system(),
        "machine": platform.machine(),
        "seed": 914901,
        "layout": "One independent eight-report input batch per policy per arm yielding sixteen decisions. Internal, direct16, erased, direct17. Wall and CPU start and end ns including tokenization. Padded tokens and number of transformer block executions. Clone and retained bytes, shared peak RSS in bytes. Checkpoint loading ns and preparation timestamps around reader setup and evidence join.",
    }, {
        "order": order,
        "ticks": ticks,
        "scores": scores,
        "tokens": tokens,
        "blocks": blocks,
        "clone": copied,
        "bytes": storage,
        "peak": np.array(peak),
        "load": np.array(load),
        "start": setup,
    }


if __name__ == "__main__":
    checkpoint, dest = map(Path, sys.argv[1:])
    out = dest / file(9149, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(checkpoint))
