"""R9234. Measure normalized source mixtures before and after Qwen's value path."""

import platform
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaygate_data as gate
import rtm_repair_memodaysoftgate_data as soft
from rtm_prefix_locks import PINS

REG = "8b92a69b9355dd9154b3bd4d2a1fcbd93927b7d1"
NAMES = ("measure", "score", "verify")
ARMS = ("gateOnce", "gateTwice", "early", "directOnce", "directTwice")


def file(n, label):
    if n not in range(9234, 9237) or label != NAMES[n - 9234]:
        raise ValueError("Unknown mixture stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymixgate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9234]), PINS[n])


def schedule():
    rng = np.random.default_rng(923401)
    points = np.column_stack(
        (rng.permutation(64)[:24], np.arange(24) % 4, rng.integers(64, size=24))
    )
    order = np.random.default_rng(923402)
    return points, np.stack([order.permutation(5) for _ in range(24)])


def measure(path):
    import qwen35_checkpoint as q
    import torch
    from rtm_repair_memodaygate_layer import GateMemory

    torch.set_num_threads(4)
    model, _ = q.load_checkpoint(path)
    block = model.model.language_model.layers[16]
    norm, mlp = block.post_attention_layernorm, block.mlp
    versions = [p._version for p in model.parameters()]
    bank, heads, raw = gate.read(9223), gate.read(9225), gate.read(9226)
    mem = GateMemory()
    mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][0]))
    points, order = schedule()
    p = torch.from_numpy(
        soft.read(9230)["posterior"][
            points[:, 0], points[:, 1], points[:, 2], 1, :
        ].copy()
    )
    features = [torch.from_numpy(raw[k]).reshape(32, 8, -1) for k in ("a", "b", "x")]
    slots = torch.arange(64).repeat_interleave(4).reshape(32, 8)
    tenants = [torch.full((8,), j, dtype=torch.long) for j in range(2)]
    readers = {
        name: tuple(
            torch.from_numpy(heads[name + "_" + k]) for k in ("loc", "sd", "w", "bias")
        )
        for name in ("gate", "concat")
    }

    def readout(params, lang, h, r):
        loc, sd, w, bias = params
        z = torch.cat((h.double(), r.double()), dim=1)
        return (((z - loc[lang]) / sd[lang]) * w[lang]).sum(1) + bias[lang]

    def run(arm, prob):
        out = []
        params = readers["gate" if arm <= 2 else "concat"]
        for tenant in tenants:
            for i, site in enumerate(slots):
                a, b, x = (v[i] for v in features)
                select = (mem.relation[tenant, site] > 0)[:, None]
                first = torch.where(select, a, b)
                other = torch.where(select, b, a)
                t = prob[i]
                lang = site % 2
                if arm <= 2:
                    g = mlp.act_fn(mlp.gate_proj(norm(x)))

                    def finish(v, g=g, x=x):
                        return x + mlp.down_proj(g * mlp.up_proj(v))

                if arm in (1, 4):
                    h1 = finish(norm(first)) if arm == 1 else x
                    h2 = finish(norm(other)) if arm == 1 else x
                    left = readout(params, lang, h1, first)
                    right = readout(params, lang, h2, other)
                    y = (1 - t) * left + t * right
                else:
                    r = (1 - t) * first.double() + t * other.double()
                    if arm == 0:
                        v = (1 - t) * norm(first) + t * norm(other)
                        h = finish(v)
                    elif arm == 2:
                        h = finish(norm(r.float()))
                    else:
                        h = x
                    y = readout(params, lang, h, r)
                out.append(y)
        y = torch.stack(out).reshape(2, 64, 4)
        return y, y > 0

    wall = np.empty((24, 5), np.int64)
    cpu = np.empty_like(wall)
    scores = np.empty((24, 5, 2, 64, 4))
    with torch.no_grad():
        for arm in range(5):
            run(arm, p[0])
        for i, row in enumerate(order):
            for arm in row.tolist():
                prob = p[i]
                c, w = process_time_ns(), perf_counter_ns()
                out, decision = run(arm, prob)
                end, stop = perf_counter_ns(), process_time_ns()
                wall[i, arm] = end - w
                cpu[i, arm] = stop - c
                scores[i, arm] = out.numpy()
                np.testing.assert_array_equal(decision.numpy(), scores[i, arm] > 0)
            if i % 8 == 7:
                print("Mixture", i + 1, flush=True)
    if not np.isfinite(scores).all() or versions != [
        v._version for v in model.parameters()
    ]:
        raise ValueError("Invalid values or changed model")
    return {
        "run": 9234,
        "registration": REG,
        "sources": [PINS[k] for k in (9223, 9225, 9226, 9230)],
        "arms": ARMS,
        "seeds": [923401, 923402],
        "revision": q.REVISION,
        "device": "cpu",
        "system": platform.system(),
        "threads": 4,
        "torch": str(torch.__version__),
        "layout": "24 histories, 5 matched paths treating both tenants separately, wall/cpu ns. State summaries and posterior available. Early control normalizes after mixing. Gate twice shares the same gate.",
    }, {"points": points, "order": order, "wall": wall, "cpu": cpu, "scores": scores}


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    out = dest / file(9234, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(path))
