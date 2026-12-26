"""R9245. Share the measured question prefix, then time four readouts on both tenants."""

import platform
import resource
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayonly_data as only
from rtm_prefix_locks import PINS

REG = "9d30f87a19934bef0aedabc8dee297f435ae82d7"
ARMS = ("alone", "off", "concat", "post")
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9245, 9248) or label != NAMES[n - 9245]:
        raise ValueError("Unknown first-read stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfirstcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9245]), PINS[n])


def schedule():
    rng = np.random.default_rng(924501)
    return rng.permutation(32), np.array(
        [[rng.permutation(4) for _ in range(5)] for _ in range(32)]
    )


class AtReadout(Exception):
    """Stop exactly at the MLP input, before charging any reader's MLP cost."""


def measure(path):
    import qwen35_checkpoint as q
    import torch
    from rtm_repair_memodaygate_layer import GateMemory
    from rtm_repair_memodaylater_layer import prompt
    from rtm_repair_memodayspan_layer import summarize

    torch.set_num_threads(4)
    model, tok = q.load_checkpoint(path)
    block = model.model.language_model.layers[16]
    norm, mlp = block.post_attention_layernorm, block.mlp
    versions = [p._version for p in model.parameters()]
    bank, heads = only.read(9237), only.gate.read(9225)
    mem = GateMemory()
    mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][0]))
    readers = [
        tuple(
            torch.from_numpy(heads[name + "_" + k]) for k in ("loc", "sd", "w", "bias")
        )
        for name in ("alone", "alone", "concat", "post")
    ]

    def encode(i):
        entries = [
            prompt(tok, j, bank["questions"][j], pair)
            for j in (2 * i, 2 * i + 1)
            for pair in bank["reports"][j]
        ]
        lines = [p + s for p, s, _, _ in entries]
        width = max(map(len, lines))
        tokens = torch.tensor([row + [row[-1]] * (width - len(row)) for row in lines])
        pos = torch.tensor([[a, b, len(p) + len(s) - 1] for p, s, a, b in entries])

        def stop(module, args):
            raise AtReadout(args[0])

        with norm.register_forward_pre_hook(stop):
            try:
                model(input_ids=tokens, use_cache=False, logits_to_keep=1)
            except AtReadout as event:
                return summarize(event.args[0], pos)
        raise RuntimeError("MLP input not reached")

    def decide(arm, i, state):
        a, b, x = state
        slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
        if arm != 1:
            route = mem.relation[:, slots] > 0
            r = torch.where(route[:, :, None], a, b)
        if arm == 0:
            g = mlp.act_fn(mlp.gate_proj(norm(x)))
            h = x + mlp.down_proj(g * mlp.up_proj(norm(r)))
        else:
            h = x if arm == 2 else x + mlp(norm(x))
            if arm != 1:
                h = torch.cat((h.expand(2, -1, -1), r), dim=-1)
        loc, sd, w, bias = readers[arm]
        lang = slots % 2
        y = (((h.double() - loc[lang]) / sd[lang]) * w[lang]).sum(-1) + bias[lang]
        if arm == 1:
            y = y.expand(2, -1)
        return y, y > 0

    sites, order = schedule()
    common = np.empty(32, np.int64)
    common_cpu = np.empty_like(common)
    wall = np.empty((32, 5, 4), np.int64)
    cpu = np.empty_like(wall)
    scores = np.empty((32, 5, 4, 2, 8))
    with torch.no_grad():
        state = encode(0)
        shared = sum(x.numel() * x.element_size() for x in state)
        for arm in range(4):
            decide(arm, 0, state)
        for n, idx in enumerate(sites, 1):
            i = int(idx)
            t, c = perf_counter_ns(), process_time_ns()
            state = encode(i)
            common_cpu[i] = process_time_ns() - c
            common[i] = perf_counter_ns() - t
            for rep, row in enumerate(order[i]):
                for j in row:
                    arm = int(j)
                    t, c = perf_counter_ns(), process_time_ns()
                    y, decision = decide(arm, i, state)
                    cpu[i, rep, arm] = process_time_ns() - c
                    wall[i, rep, arm] = perf_counter_ns() - t
                    scores[i, rep, arm] = y.numpy()
                    if not np.array_equal(decision.numpy(), scores[i, rep, arm] > 0):
                        raise ValueError("Changed action on export")
            if n % 4 == 0:
                print(
                    "Prefix",
                    n,
                    round(common[sites[:n]].sum() / 1e9, 2),
                    "s",
                    flush=True,
                )
    if not np.isfinite(scores).all() or versions != [
        p._version for p in model.parameters()
    ]:
        raise ValueError("Invalid values or changed weights")
    size = np.array(
        [sum(p.numel() * p.element_size() for p in params) for params in readers]
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    return {
        "run": 9245,
        "registration": REG,
        "sources": [PINS[n] for n in (9225, 9237)],
        "revision": q.REVISION,
        "arms": ARMS,
        "seed": 924501,
        "threads": 4,
        "torch": str(torch.__version__),
        "system": platform.system(),
        "device": "cpu",
        "layout": "Natural site order for data, sites for execution order. Common ns from tokenization through attention residual and pooled reports. Per-path ns to decision, five repetitions for two tenants sharing eight prompts. Peak RSS for entire process, shared feature and per-reader bytes.",
    }, {
        "sites": sites,
        "order": order,
        "common": common,
        "commonCPU": common_cpu,
        "wall": wall,
        "cpu": cpu,
        "scores": scores,
        "heads": size,
        "shared": np.asarray(shared),
        "rss": np.asarray(rss),
    }


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    out = dest / file(9245, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(path))
