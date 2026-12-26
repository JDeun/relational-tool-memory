"""R9106. One full, uncached, CPU route per batch, including tokenization."""

import platform
import resource
import sys
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaystrengthen_data as source
from rtm_prefix_locks import PINS

REG = "c016938be20329a0447d2527197bf4b91f84b2b9"
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9106, 9109) or label != NAMES[n - 9106]:
        raise ValueError("Unknown action cost result")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayactioncost-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9106]), PINS[n])


def schedule():
    rng = np.random.default_rng(910601)
    pairs = rng.permutation(list(np.ndindex(32, 2)))
    variants = np.array(list(permutations(range(3))))
    paths = np.concatenate([np.tile(variants, (10, 1)), rng.permutation(variants)[:4]])
    return np.column_stack([pairs, rng.permutation(paths)])


class Halt(Exception):
    """Stop the forward call before executing any unneeded blocks."""


def prepare(obs, ep):
    import rtm_repair_memodaythin_layer as layer
    import torch
    from rtm_repair_memodaytenantflip_layer import Memory

    start = perf_counter_ns()
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    mem = Memory(obs)
    left = torch.from_numpy(ep["left"])
    right = torch.from_numpy(ep["right"][0])
    before = perf_counter_ns()
    mem.update(left, right)
    joined = perf_counter_ns()
    # The direct path needs a single regression and the same mutable evidence.
    # Own the column instead of retaining a view of the full projection.
    direct = (
        mem.loc,
        mem.sd,
        mem.slopes[:, :, 0].clone(),
        mem.bias[:, 0].clone(),
        mem.first,
        mem.second,
        mem.relation,
    )
    after = perf_counter_ns()

    def size(tensors):
        return sum(t.untyped_storage().nbytes() for t in tensors)

    reader = size(head.buffers())
    storage = np.array([size(mem.buffers()) + reader, size(direct), reader])
    return (mem, direct, head), storage, np.array([start, before, joined, after])


def run(net, tok, obs, models, i, tenant, arm):
    import rtm_repair_memodaythin_layer as layer
    import torch
    from rtm_repair_memodayreroute_run import readout

    mem, direct, head = models
    slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
    lang = slots % 2
    lines = [
        layer.prompt(tok, j, obs["questions"][j], r)
        for j in range(2 * i, 2 * i + 2)
        for r in obs["reports"][j]
    ]
    width = max(map(len, lines))
    ids = torch.tensor([line + [line[-1]] * (width - len(line)) for line in lines])
    row = torch.arange(8)
    col = torch.tensor([len(line) - 1 for line in lines])
    layers = net.model.language_model.layers
    visits = []
    result = []
    copied = []

    def signed(module, args):
        x = args[0]
        h = x[row, col]
        visits.append(17)
        if arm == 1:
            loc, sd, w, b, _, _, s = direct
            z = (h - loc[lang]) / sd[lang]
            f = (z * w[lang]).sum(-1) + b[lang]
            result.append(s[tenant, slots] * f)
            raise Halt
        f, b = mem.read(h, lang).unbind(-1)
        amount = 2 * mem.relation[tenant, slots] * f - b
        edited = x.clone()
        copied.append(edited.numel() * edited.element_size())
        edited[row, col] = h + amount[:, None] * mem.unit[lang]
        return (edited, *args[1:])

    def finish(module, args):
        visits.append(18)
        result.append(readout(args[0][row, col], head, lang))
        raise Halt

    with ExitStack() as stack:
        if arm != 2:
            stack.enter_context(layers[17].register_forward_pre_hook(signed))
        if arm != 1:
            stack.enter_context(layers[18].register_forward_pre_hook(finish))
        try:
            net(input_ids=ids, use_cache=True, logits_to_keep=1)
        except Halt:
            pass
    if (
        visits != ([17, 18], [17], [18])[arm]
        or len(result) != 1
        or len(copied) != int(arm == 0)
    ):
        raise ValueError("Unexpected computation depth")
    value = result[0]
    return value, value > 0, visits[-1], sum(copied), ids.numel()


def measure(path, root):
    import qwen35_checkpoint as q
    import torch

    torch.set_num_threads(4)
    obs, ep = [
        io.load(root / source.file(n, k).name, PINS[n])
        for n, k in ((9097, "data"), (9098, "extra"))
    ]
    load = perf_counter_ns()
    net, tok = q.load_checkpoint(path)
    ready = perf_counter_ns()
    versions = [v._version for v in net.parameters()]
    models, storage, init = prepare(obs, ep)
    order = schedule()
    ticks = np.empty((32, 2, 3, 2, 2), np.int64)
    scores = np.empty((32, 2, 3, 2, 4))
    depth = np.empty((32, 2, 3), int)
    copied = np.empty_like(depth)
    tokens = np.empty_like(depth)
    with torch.no_grad():
        for arm in range(3):
            run(net, tok, obs, models, 0, 0, arm)
        print("Warm-up complete", flush=True)
        for pos, entry in enumerate(order):
            i, t, *arms = map(int, entry)
            for a in arms:
                wall, cpu = perf_counter_ns(), process_time_ns()
                result = run(net, tok, obs, models, i, t, a)
                end_cpu, end_wall = process_time_ns(), perf_counter_ns()
                ticks[i, t, a] = [[wall, end_wall], [cpu, end_cpu]]
                value, answer, depth[i, t, a], copied[i, t, a], tokens[i, t, a] = result
                scores[i, t, a] = value.numpy().reshape(2, 4)
                if not torch.equal(value > 0, answer):
                    raise ValueError("Decision mismatch")
                del result, value, answer
            if (pos + 1) % 4 == 0:
                print(
                    "Paired batches",
                    pos + 1,
                    "of 64, seconds",
                    round((perf_counter_ns() - ready) / 1e9, 1),
                    flush=True,
                )
    if (
        versions != [v._version for v in net.parameters()]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Model changed or nonfinite scores")
    if (
        not (tokens == tokens[:, :, :1]).all()
        or not (copied[:, :, 0] == tokens[:, :, 0] * 1024 * 4).all()
        or copied[:, :, 1:].any()
    ):
        raise ValueError("Unexpected padding or clone volume")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    return {
        "run": 9106,
        "registration": REG,
        "sources": [PINS[9097], PINS[9098]],
        "revision": q.REVISION,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "system": platform.system(),
        "machine": platform.machine(),
        "seed": 910601,
        "layout": "32 policies x 2 tenants x amplified, signed f, erased. Start/end ns on wall and CPU from tokenization through decisions. Scores language x report. Depth and padded tokens. Bytes per path include only retained non-backbone tensors required, clone bytes per batch only for residual write. Shared process RSS high water in bytes. Load duration ns includes checkpoint verification. Preparation wall marks ns delimit head and memory construction, join and direct column copies.",
    }, {
        "order": order,
        "ticks": ticks,
        "scores": scores,
        "depth": depth,
        "bytes": storage,
        "clone": copied,
        "tokens": tokens,
        "peak": np.array(rss),
        "start": init,
        "load": np.array(ready - load),
    }


if __name__ == "__main__":
    checkpoint, root, dest = map(Path, sys.argv[1:])
    out = dest / file(9106, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(checkpoint, root))
