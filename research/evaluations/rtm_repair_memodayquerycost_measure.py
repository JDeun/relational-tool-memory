"""R9166. One requested institution. Four isolated, counterbalanced paths."""

import platform
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayquerysign_data as source
from rtm_prefix_locks import PINS

REG = "20344b10676df0b657dfff3ad02b35665db4bae6"
NAMES = ("measure", "score", "verify")
ARMS = ("query", "direct16", "erased", "direct17")


def file(n, label):
    if n not in range(9166, 9169) or label != NAMES[n - 9166]:
        raise ValueError("Unknown query timing stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayquerycost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9166]), PINS[n])


def schedule():
    rng = np.random.default_rng(916601)
    order = rng.permutation(32).reshape(4, 8)
    single = rng.integers(4, size=(32, 2))
    # Each path follows every other path once and occupies each position once.
    arms = (np.arange(4)[:, None] + np.array([0, 1, 3, 2])) % 4
    return order, single, arms


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


class Halt(Exception):
    """Stop just before block seventeen."""


def prepare(bank, arm):
    import torch
    from rtm_repair_memodayquerysign_train import QueryMemory

    heads = source.read(9157)
    name = ("internal", "x", "internal", "y")[arm]
    head = tuple(
        torch.from_numpy(heads[name + "_" + k]) for k in ("loc", "sd", "w", "bias")
    )
    mem = None
    retained = list(head)
    if arm != 2:
        mem = QueryMemory()
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][0]))
        retained.extend(mem.buffers())
    return mem, head, sum(t.numel() * t.element_size() for t in retained)


def run(net, tok, bank, reader, arm, i, which):
    import torch
    from rtm_repair_memodaythin_layer import prompt

    mem, head, _ = reader
    items = (
        [(2 * i + j, k) for j in (0, 1) for k in range(4)]
        if which is None
        else [(2 * i + which[0], which[1])]
    )
    lines = [
        prompt(tok, j, bank["questions"][j], bank["reports"][j, k]) for j, k in items
    ]
    slots = torch.tensor([j for j, _ in items])
    lang = slots % 2
    width = max(map(len, lines))
    ids = torch.tensor([x + [x[-1]] * (width - len(x)) for x in lines])
    row = torch.arange(len(lines))
    col = torch.tensor([len(x) - 1 for x in lines])
    block = net.model.language_model.layers[16]
    states = []

    def stop(module, args, kwargs):
        states.append((args[0], kwargs.get("attention_mask")))
        raise Halt

    with block.register_forward_pre_hook(stop, with_kwargs=True):
        try:
            net(input_ids=ids, use_cache=False, logits_to_keep=1)
        except Halt:
            pass
    ((h, mask),) = states
    x = h[row, col]
    copied = 0
    if arm != 1:
        attn = block.linear_attn

        def attention():
            return attn(
                hidden_states=block.input_layernorm(h),
                cache_params=None,
                attention_mask=mask,
            )[row, col]

        if arm == 0:
            kernel = attn.chunk_gated_delta_rule

            def sign(query, key, value, **kwargs):
                nonlocal copied
                q = query.clone()
                copied += q.numel() * q.element_size()
                q[row, col] = mem(query[row, col], slots, 0)
                return kernel(q, key, value, **kwargs)

            with patch.object(attn, "chunk_gated_delta_rule", sign):
                a = attention()
            if not copied:
                raise ValueError("Missing memory edit")
        else:
            a = attention()
        # Last block's MLP is token-local. Skip unused positions on all arms.
        r = x + a
        x = r + block.mlp(block.post_attention_layernorm(r))
    loc, sd, w, b = head
    score = (((x.double() - loc[lang]) / sd[lang]) * w[lang]).sum(-1) + b[lang]
    if arm in (1, 3):
        score = mem.relation[0, slots] * score
    return score, score > 0, sum(map(len, lines)), ids.numel(), copied


def worker(checkpoint, dest, group, arm):
    import qwen35_checkpoint as q
    import torch
    from rtm_repair_memodayquerysign_train import QueryMemory  # noqa: F401
    from rtm_repair_memodaythin_layer import prompt  # noqa: F401

    torch.set_num_threads(4)
    bank = source.read(9155)
    order, single, _ = schedule()
    indices = order[group]
    begin = perf_counter_ns()
    net, tok = q.load_checkpoint(checkpoint)
    load = perf_counter_ns() - begin
    memory = [peak()]
    versions = [p._version for p in net.parameters()]
    start = perf_counter_ns()
    reader = prepare(bank, arm)
    setup = perf_counter_ns() - start
    result = {k: np.empty((8, 3), np.int64) for k in ("tokens", "padded", "clone")}
    result["ticks"] = np.empty((8, 3, 2, 2), np.int64)
    result["scores"] = np.empty((8, 10), float)

    def call(i, j):
        return run(
            net, tok, bank, reader, arm, i, None if j == 2 else (j, int(single[i, j]))
        )

    with torch.no_grad():
        call(0, 0)
        call(0, 2)
        memory.append(peak())
        for pos, i in enumerate(indices.tolist()):
            for j in (0, 1, 2) if pos % 2 == 0 else (2, 0, 1):
                wall, cpu = perf_counter_ns(), process_time_ns()
                answer = call(i, j)
                end_cpu, end_wall = process_time_ns(), perf_counter_ns()
                result["ticks"][pos, j] = [[wall, end_wall], [cpu, end_cpu]]
                (
                    score,
                    decision,
                    result["tokens"][pos, j],
                    result["padded"][pos, j],
                    result["clone"][pos, j],
                ) = answer
                if not torch.equal(decision, score > 0):
                    raise ValueError("Decision mismatch")
                result["scores"][pos, j : j + len(score)] = score.numpy()
                del answer, score, decision
        memory.append(peak())
    if (
        versions != [p._version for p in net.parameters()]
        or not np.isfinite(result["scores"]).all()
    ):
        raise ValueError("Model changed or nonfinite output")
    np.savez(
        dest,
        **result,
        load=load,
        setup=setup,
        peak=memory,
        bytes=reader[2],
        version=np.array(str(torch.__version__)),
        threads=torch.get_num_threads(),
    )
    print(
        "Finished",
        group + 1,
        ARMS[arm],
        round((perf_counter_ns() - begin) / 1e9, 1),
        flush=True,
    )


def measure(checkpoint):
    import qwen35_checkpoint as q

    order, single, arms = schedule()
    result = {"order": order, "single": single, "arms": arms}
    versions = set()
    with TemporaryDirectory() as tmp:
        for group, seq in enumerate(arms.tolist()):
            for arm in seq:
                dest = Path(tmp) / f"{group}-{arm}.npz"
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "worker",
                        str(checkpoint),
                        str(dest),
                        str(group),
                        str(arm),
                    ],
                    check=True,
                )
                with np.load(dest, allow_pickle=False) as raw:
                    versions.add(str(raw["version"]))
                    if int(raw["threads"]) != 4:
                        raise ValueError("Thread count changed")
                    for k in (
                        "scores",
                        "tokens",
                        "padded",
                        "clone",
                        "ticks",
                        "load",
                        "setup",
                        "peak",
                        "bytes",
                    ):
                        a = raw[k]
                        if k in ("load", "setup", "peak", "bytes"):
                            shape, index = (4, 4, *a.shape), (group, arm)
                        else:
                            shape, index = (32, 4, *a.shape[1:]), (order[group], arm)
                        if k not in result:
                            result[k] = np.empty(shape, a.dtype)
                        result[k][index] = a
    if len(versions) != 1:
        raise ValueError("Different torch versions")
    return {
        "run": 9166,
        "registration": REG,
        "sources": [PINS[n] for n in (9155, 9157)],
        "revision": q.REVISION,
        "torch": versions.pop(),
        "threads": 4,
        "system": platform.system(),
        "machine": platform.machine(),
        "seed": 916601,
        "arms": ARMS,
        "layout": "First institution with clean evidence. Fresh process per group of eight policies and method. Ticks by policy, method, English single/Korean single/eight reports, wall/CPU, start/end ns. Scores two singles then batch. Real and padded tokens and explicit query copy bytes. Separate load and setup ns, peak RSS bytes after load/warm/final, retained reader and relation tensor bytes by group and method. All paths stop before block 17 or use its attention and final-token MLP, no cache.",
    }, result


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        checkpoint, dest = map(Path, sys.argv[1:])
        out = dest / file(9166, "measure").name
        if out.exists() or out.with_suffix(".npz").exists():
            raise FileExistsError(out)
        io.save(out, *measure(checkpoint))
