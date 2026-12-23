"""R9248. Fixed questions, mutable identity-checked relations and a 4 KiB score cache."""

import platform
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayonly_data as only
from rtm_prefix_locks import PINS

REG = "050e0ebf23fbb4bbf8b874f0f19696cea6b655a1"
ARMS = ("alone", "off", "concat", "post")
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9248, 9251) or label != NAMES[n - 9248]:
        raise ValueError("Invalid fixed-input cache stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypaircache-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9248]), PINS[n])


def schedule():
    rng = np.random.default_rng(924801)
    return np.stack([rng.permutation(8) for _ in range(24)])


def measure(path):
    import qwen35_checkpoint as q
    import torch
    from rtm_repair_memodaygate_layer import GateMemory

    torch.set_num_threads(4)
    model, _ = q.load_checkpoint(path)
    versions = [p._version for p in model.parameters()]
    block = model.model.language_model.layers[16]
    norm, mlp = block.post_attention_layernorm, block.mlp
    bank, raw, heads = only.read(9237), only.read(9238), only.gate.read(9225)
    left, right = (torch.from_numpy(bank[key]) for key in ("left", "right"))
    x = torch.from_numpy(raw["x"])
    reports = torch.from_numpy(np.stack([raw["a"], raw["b"]]))
    del raw
    lang = torch.arange(64) % 2
    readers = [
        tuple(
            torch.from_numpy(heads[name + "_" + k]) for k in ("loc", "sd", "w", "bias")
        )
        for name in ("alone", "alone", "concat", "post")
    ]

    def endpoints(arm):
        if arm == 0:
            gate = mlp.act_fn(mlp.gate_proj(norm(x)))
            h = x + mlp.down_proj(gate * mlp.up_proj(norm(reports)))
        else:
            h = x if arm == 2 else x + mlp(norm(x))
            if arm != 1:
                h = torch.cat((h.expand_as(reports), reports), dim=-1)
        loc, sd, w, bias = readers[arm]
        y = (((h.double() - loc[lang, None]) / sd[lang, None]) * w[lang, None]).sum(
            -1
        ) + bias[lang, None]
        # Fixed-size payload even for the source-blind control.
        return y.expand(2, -1, -1).contiguous()

    def size(*tensors):
        return sum(a.untyped_storage().nbytes() for a in tensors)

    order = schedule()
    wall = np.empty((24, 4, 2, 4), np.int64)
    cpu = np.empty_like(wall)
    scores = np.empty((*wall.shape, 2, 64, 4))
    relation = np.empty((*wall.shape, 2, 64), np.int8)
    retained = np.zeros((4, 2), np.int64)

    def cycle(run, j):
        # A cycle owns exactly one immutable question/report set and one reader.
        # Only the evidence may change. A different input starts a new cycle.
        arm, cache = divmod(j, 2)
        mem = GateMemory()
        saved = None
        for stage, epoch in enumerate((0, None, 1, 2)):
            tick, c = perf_counter_ns(), process_time_ns()
            if epoch is not None:
                mem.update(left, right[epoch])
            if saved is None:
                values = endpoints(arm)
                if cache:
                    saved = values
            else:
                values = saved
            y = torch.where(mem.relation[:, :, None] > 0, values[0], values[1])
            decision = y > 0
            proc = process_time_ns() - c
            elapsed = perf_counter_ns() - tick
            k = (run, arm, cache, stage)
            wall[k], cpu[k] = elapsed, proc
            relation[k] = mem.relation.numpy()
            scores[k] = y.numpy()
            if not np.array_equal(decision.numpy(), scores[k] > 0):
                raise ValueError("Inconsistent binary decisions")
            del values, y, decision
        retained[arm, cache] = size(saved) if cache else 0
        return size(mem.first, mem.second, mem.relation)

    with torch.no_grad():
        for i in range(8):
            evidence = cycle(0, i)
        for i, row in enumerate(order):
            for j in row:
                if cycle(i, int(j)) != evidence:
                    raise ValueError("Evidence footprint changed")
            if i % 6 == 5:
                print("Cycles", i + 1, flush=True)
    if not np.isfinite(scores).all() or versions != [
        p._version for p in model.parameters()
    ]:
        raise ValueError("Non-finite output or changed model")
    return {
        "run": 9248,
        "registration": REG,
        "sources": [PINS[n] for n in (9225, 9237, 9238)],
        "seed": 924801,
        "arms": ARMS,
        "revision": q.REVISION,
        "torch": str(torch.__version__),
        "system": platform.system(),
        "threads": 4,
        "device": "cpu",
        "layout": "Replicate, reader, recompute or cache, initial / unchanged / damaged / restored. Wall and CPU ns from evidence update through 512 decisions. Only fixed-input endpoint storage is counted against 4096 bytes. Shared vectors and raw evidence plus relation bytes separate.",
    }, {
        "order": order,
        "wall": wall,
        "cpu": cpu,
        "scores": scores,
        "relation": relation,
        "bytes": retained,
        "evidence": np.asarray(evidence),
        "shared": np.asarray(size(x, reports)),
    }


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    out = dest / file(9248, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(path))
