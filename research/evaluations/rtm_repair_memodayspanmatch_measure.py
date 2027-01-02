"""R9220. Measure the best direct readout and alternatives with the same cached spans."""

import platform
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayspan_data as span
from rtm_prefix_locks import PINS

REG = "b01d7b26dd14af81742939f80ac832662f62f507"
ARMS = ("internal", "erased", "pooled", "concat", "folded", "input")
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9220, 9223) or label != NAMES[n - 9220]:
        raise ValueError("Unknown matched timing stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayspanmatch-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9220]), PINS[n])


def schedule():
    rng = np.random.default_rng(922001)
    return np.stack(
        [
            np.roll(base, j)
            for base in (rng.permutation(6) for _ in range(4))
            for j in range(6)
        ]
    )


def fold(loc, sd, w, b):
    weight = w / sd
    return weight[:, :1024], weight[:, 1024:], b - (weight * loc).sum(1)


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
    left, right = torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"])
    features = [torch.from_numpy(raw[k]).reshape(32, 8, -1) for k in ("a", "b", "x")]
    slots = torch.arange(64).repeat_interleave(4).reshape(32, 8)
    tenant_ids = [torch.full((8,), j) for j in range(2)]
    readers = [
        tuple(
            torch.from_numpy(heads[k + "_" + name])
            for name in ("loc", "sd", "w", "bias")
        )
        for k in ("internal", "internal", "pooled", "concat", "concat", "input")
    ]
    start = perf_counter_ns()
    readers[4] = fold(*readers[4])
    setup = perf_counter_ns() - start

    def size(ts):
        return sum(v.numel() * v.element_size() for v in ts)

    headbytes = np.asarray([size(t) for t in readers])
    inputs = np.asarray(
        [
            size(features[j] for j in subset)
            for subset in ((0, 1, 2), (2,), (0, 1), (0, 1, 2), (0, 1, 2), (0, 1, 2))
        ]
    )

    def run(arm, t):
        mem.update(left, right[t])
        outputs = []
        for tenant in tenant_ids:
            for i, site in enumerate(slots):
                a, b, x = (v[i] for v in features)
                lang = site % 2
                if arm in (0, 5):
                    value = x + mem.delta(a, b, x, site, tenant)
                elif arm == 1:
                    value = x
                else:
                    r = torch.where((mem.relation[tenant, site] > 0)[:, None], a, b)
                    if arm == 4:
                        w1, w2, bias = readers[4]
                        outputs.append(
                            (x.double() * w1[lang]).sum(1)
                            + (r.double() * w2[lang]).sum(1)
                            + bias[lang]
                        )
                        continue
                    value = r if arm == 2 else torch.cat((x, r), dim=-1)
                if arm <= 1:
                    value = value + block.mlp(block.post_attention_layernorm(value))
                loc, sd, w, bias = readers[arm]
                outputs.append(
                    (((value.double() - loc[lang]) / sd[lang]) * w[lang]).sum(1)
                    + bias[lang]
                )
        scores = torch.stack(outputs).reshape(2, 64, 4)
        return scores, scores > 0

    sequence = schedule()
    wall, cpu, changes = (np.zeros((24, 6, 3), np.int64) for _ in range(3))
    drift = np.empty_like(wall, dtype=float)
    with torch.no_grad():
        scores = torch.stack(
            [torch.stack([run(arm, t)[0] for t in range(3)]) for arm in range(6)], dim=1
        )
        for i, order in enumerate(sequence):
            for arm in order.tolist():
                for t in range(3):
                    c, w = process_time_ns(), perf_counter_ns()
                    output, pred = run(arm, t)
                    end, stop = perf_counter_ns(), process_time_ns()
                    wall[i, arm, t] = end - w
                    cpu[i, arm, t] = stop - c
                    drift[i, arm, t] = (output - scores[t, arm]).abs().max().item()
                    changes[i, arm, t] = torch.count_nonzero(
                        pred != (scores[t, arm] > 0)
                    ).item()
            if i % 6 == 5:
                print("Round", i + 1, flush=True)
    if (
        versions != [p._version for p in model.parameters()]
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Changed model or invalid scores")
    return {
        "run": 9220,
        "registration": REG,
        "sources": [PINS[k] for k in (9206, 9208, 9209)],
        "revision": q.REVISION,
        "arms": ARMS,
        "threads": 4,
        "device": "cpu",
        "torch": str(torch.__version__),
        "system": platform.system(),
        "seed": 922001,
        "layout": "24 rotations, methods, clean/damaged/restored. Clocks in ns include both tenants in separate groups of eight and one evidence update per phase. Drift and changed decisions against warm scores. Input bytes exclude common slots and evidence. Fold setup ns.",
    }, {
        "sequence": sequence,
        "wall": wall,
        "cpu": cpu,
        "changes": changes,
        "drift": drift,
        "scores": scores.numpy(),
        "inputBytes": inputs,
        "headBytes": headbytes,
        "setup": np.asarray(setup),
    }


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    out = dest / file(9220, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(path))
