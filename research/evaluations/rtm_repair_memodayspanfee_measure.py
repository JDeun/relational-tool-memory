"""R9217. Marginal price of evaluating a second potential source from stored spans."""

import platform
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayspan_data as span
import rtm_repair_memodayspancap_data as cap  # noqa: F401
from rtm_prefix_locks import PINS

REG = "67a690cb5958ed3ebba2f2ebe63c6a02dbab329b"
NAMES = ("measure", "score", "verify")
ARMS = ("internal", "pooled")


def file(n, label):
    if n not in range(9217, 9220) or label != NAMES[n - 9217]:
        raise ValueError("Invalid alternate-price stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayspanfee-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9217]), PINS[n])


def schedule():
    rng = np.random.default_rng(921701)
    return np.stack(
        [
            np.roll(seq, j)
            for seq in (rng.permutation(6) for _ in range(4))
            for j in range(6)
        ]
    )


def measure(path):
    import qwen35_checkpoint as q
    import torch
    from rtm_repair_memodayspan_layer import SpanMemory

    torch.set_num_threads(4)
    model, _ = q.load_checkpoint(path)
    block = model.model.language_model.layers[16]
    versions = [p._version for p in model.parameters()]
    raw, heads, bank = span.read(9209), span.read(9208), span.read(9206)
    mem = SpanMemory()
    mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][0]))
    features = [torch.from_numpy(raw[k]).reshape(32, 8, -1) for k in ("a", "b", "x")]
    slots = torch.arange(64).repeat_interleave(4).reshape(32, 8)
    readers = [
        [torch.from_numpy(heads[k + "_" + s]) for s in ("loc", "sd", "w", "bias")]
        for k in ARMS
    ]

    def byte_sum(ts):
        return sum(x.numel() * x.element_size() for x in ts)

    sizes = np.asarray(
        [
            byte_sum(features),
            byte_sum(features[:2]),
            byte_sum(mem.buffers()),
            byte_sum(readers[0]),
            byte_sum(readers[1]),
            byte_sum([slots]),
        ]
    )

    def run(arm, mode, prior):
        answers = []
        loc, sd, w, bias = readers[arm]
        for i in range(32):
            a, b, x = (v[i] for v in features)
            site = slots[i]
            if mode == 2:
                site = site.repeat(2)
                a, b = (v.repeat(2, 1) for v in (a, b))
                if arm == 0:
                    x = x.repeat(2, 1)
                tenant = torch.arange(2).repeat_interleave(8)
            else:
                tenant = torch.full_like(site, mode)
            if arm == 0:
                z = x + mem.delta(a, b, x, site, tenant)
                value = z + block.mlp(block.post_attention_layernorm(z))
            else:
                value = torch.where((mem.relation[tenant, site] > 0)[:, None], a, b)
            lang = site % 2
            pred = (((value.double() - loc[lang]) / sd[lang]) * w[lang]).sum(1) + bias[
                lang
            ] > 0
            answers.append(pred.reshape(-1, 2, 4))
        decisions = torch.stack(answers, dim=1).reshape(-1, 64, 4)
        if mode == 0:
            return decisions[0], None
        first = prior if mode == 1 else decisions[0]
        limit = 2 * (first != decisions[-1]).reshape(32, 8).sum(1)
        return decisions[-1] if mode == 1 else decisions, limit

    sequence = schedule()
    wall = np.empty((24, 2, 3), np.int64)
    cpu = np.empty_like(wall)
    singles = np.empty((2, 2, 64, 4), bool)
    joint = np.empty_like(singles)
    bounds = np.empty((2, 2, 32), int)
    with torch.no_grad():
        saved = []
        for arm in range(2):
            first = run(arm, 0, None)[0]
            saved.append(first)
            singles[arm, 0] = first.numpy()
            singles[arm, 1], bounds[arm, 0] = run(arm, 1, first)
            joint[arm], bounds[arm, 1] = run(arm, 2, first)
        mismatches = np.zeros_like(wall)
        for i, row in enumerate(sequence):
            for index in row.tolist():
                arm, mode = divmod(index, 3)
                c, t = process_time_ns(), perf_counter_ns()
                output, limit = run(arm, mode, saved[arm])
                stop, end = perf_counter_ns(), process_time_ns()
                wall[i, arm, mode] = stop - t
                cpu[i, arm, mode] = end - c
                expected = singles[arm, mode] if mode < 2 else joint[arm]
                mismatches[i, arm, mode] = np.count_nonzero(output.numpy() != expected)
                if mode:
                    mismatches[i, arm, mode] += np.count_nonzero(
                        limit.numpy() != bounds[arm, mode - 1]
                    )
    if versions != [p._version for p in model.parameters()]:
        raise ValueError("Model changed")
    return {
        "run": 9217,
        "registration": REG,
        "sources": [PINS[k] for k in (9206, 9208, 9209)],
        "revision": q.REVISION,
        "seed": 921701,
        "arms": ARMS,
        "threads": 4,
        "torch": str(torch.__version__),
        "system": platform.system(),
        "layout": "First tenant, extra tenant plus bound, both plus bound. Times in ns over 32 batches of 8 or 16. Input state bytes internal, pooled, shared memory, each head, slots. Loads, layers before 17th FFN, pooling and the SQL table excluded.",
    }, {
        "sequence": sequence,
        "wall": wall,
        "cpu": cpu,
        "singles": singles,
        "joint": joint,
        "bounds": bounds,
        "mismatches": mismatches,
        "sizes": sizes,
    }


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    out = dest / file(9217, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(path))
