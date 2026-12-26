"""BATTEN. Time routing, editing and a synthetic MLP/linear attention pair.

The terminal projection may operate on just two summaries when the read
weights are already known. No checkpoint or remote experiment data needed.
"""

import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_gudgeon_mix import exchange
from rtm_repair_memodaydory_gudgeon_policy import distinct, local_context, predict
from rtm_repair_memodaydory_model import Dory

STEPS = 24
MODES = ("full", "fold")
OUT = "model.layers.2.mixer.out_proj"


class Pooled(Dory):
    """Return pooled output directly, never materialize T output rows."""

    def linear(self, name, x):
        if name != OUT:
            return super().linear(name, x)
        result = F.linear(torch.bmm(self.pool, x), self.w[name + ".weight"])
        bias = self.w.get(name + ".bias")
        if bias is not None:
            result += self.pool.sum(-1, keepdim=True) * bias
        return result

    def terminal(self, h, pool):
        self.pool = pool
        key = "model.layers.2."
        u = self.norm(h) * self.w[key + "norm.weight"]
        if self.c["layer_types"][2] != "linear_attention":
            raise ValueError("Expected a terminal linear attention layer")
        return torch.bmm(pool, h) + self.mix(u, key + "mixer.", "linear_attention")


def inputs():
    rng = torch.Generator().manual_seed(998501)

    def noise(*shape):
        return torch.randn(*shape, dtype=torch.float32, generator=rng)

    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 3,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "linear_num_householder": 3,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
    }
    w = {
        "model.layers.1.norm.weight": 1 + noise(512) / 10,
        "model.layers.2.norm.weight": 1 + noise(512) / 10,
    }
    w["model.layers.1.mixer.up_proj.weight"] = noise(1536, 512) / math.sqrt(512)
    w["model.layers.1.mixer.down_proj.weight"] = noise(512, 1536) / math.sqrt(1536)
    k = "model.layers.2.mixer."
    for tag, n in zip(
        ("v", "k", "q", "a", "b", "z", "out"),
        (1536, 768, 256, 8, 24, 512, 512),
        strict=True,
    ):
        w[k + tag + "_proj.weight"] = noise(n, 512) / math.sqrt(512)
    w[k + "conv1d.weight"] = noise(2560, 1, 4) * 0.5
    w[k + "A_log"] = noise(8) * 0.1
    w[k + "dt_bias"] = noise(8)
    w[k + "norm.weight"] = 1 + noise(512) / 10
    params = [noise(2, 512, 4), noise(512, 3), noise(1024)]
    data = [noise(4, 64, 512) for _ in range(4)]
    digest = hashlib.sha256()
    for x in [*w.values(), *params, *data]:
        digest.update(memoryview(x.numpy()))
    return cfg, w, params, data, digest.hexdigest()


def route(x, q, v):
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    _, p = predict(*local_context(x, mask), mask, q, v)
    slots = distinct(p, mask)
    pool = torch.stack((p[:, 0], torch.full_like(p[:, 0], 1 / x.size(1))), 1)
    return p, pool, slots


def score(net, mode, x, params, ref=False):
    q, v, head = params
    p, pool, slots = route(x, q, v)
    if ref:
        x, p, pool, v, head = (a.double() for a in (x, p, pool, v, head))
    skip = torch.arange(len(x)) % 2 == 0
    state, _, _ = exchange(x, p, pool, slots, unit(v[:, 0]), skip)
    h = net.layer(state, 1)
    if mode == "fold":
        result = net.terminal(h, pool)
    elif mode == "full":
        result = torch.bmm(pool, net.layer(h, 2))
    else:
        raise ValueError("Unknown mode")
    return unit(result.flatten(1)) @ head


def order():
    for repeat in (1, 2, 3):
        for mode in MODES[::-1] if repeat == 2 else MODES:
            yield repeat, mode


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.inference_mode()
def trial(mode):
    if sys.platform != "darwin":
        raise ValueError("Darwin RSS required")
    cfg, w, params, data, digest = inputs()
    net = (Pooled if mode == "fold" else Dory)(cfg, w)
    ns = []
    values = torch.empty(STEPS, 4)
    start = peak()
    for x in data[:2]:
        score(net, mode, x, params)
    t0 = perf_counter_ns()
    for i in range(STEPS):
        before = perf_counter_ns()
        values[i] = score(net, mode, data[i % 4], params)
        ns.append(perf_counter_ns() - before)
    elapsed = perf_counter_ns() - t0
    end = peak()
    if not torch.isfinite(values).all():
        raise ArithmeticError("Invalid scores")
    return {
        "mode": mode,
        "digest": digest,
        "startPeak": start,
        "peak": end,
        "batchNs": ns,
        "totalNs": elapsed,
        "scores": values.tolist(),
    }


def measure():
    rows = []
    for repeat, mode in order():
        child = subprocess.check_output(
            [sys.executable, __file__, "trial", mode], text=True
        )
        rows.append(dict(json.loads(child), repeat=repeat))
    return {
        "runs": rows,
        "torch": str(torch.__version__),
        "machine": platform.machine(),
    }


@torch.inference_mode()
def check(data):
    rows = data["runs"]
    if [(r["repeat"], r["mode"]) for r in rows] != list(order()):
        raise ValueError("Unmatched schedule")
    cfg, w, params, samples, digest = inputs()
    net = Dory(cfg, {k: z.double() for k, z in w.items()})
    ref = torch.stack([score(net, "full", x, params, True) for x in samples])
    result = {k: [] for k in MODES}
    for row in rows:
        ns = row["batchNs"]
        observed = torch.tensor(row["scores"], dtype=torch.float64)
        if (
            len(ns) != STEPS
            or min(ns) <= 0
            or sum(ns) > row["totalNs"]
            or row["digest"] != digest
            or not 0 < row["startPeak"] <= row["peak"]
            or not torch.equal(observed[:4].repeat(STEPS // 4, 1), observed)
        ):
            raise ValueError("Malformed record")
        err = float((observed[:4] - ref).abs().max())
        matches = int(((observed[:4] > 0) == (ref > 0)).sum())
        if not err <= 1e-4 or matches != 16:
            raise ArithmeticError("Reference failed")
        result[row["mode"]].append(
            {
                "error": err,
                "matches": matches,
                "ms": row["totalNs"] / 1e6,
                "medianMs": statistics.median(ns) / 1e6,
                "p95Ms": sorted(ns)[math.ceil(0.95 * STEPS) - 1] / 1e6,
                "usPerMatch": row["totalNs"] / (STEPS * 4 * 1000),
                "peak": row["peak"],
                "extra": row["peak"] - row["startPeak"],
            }
        )
    wins = {
        k: sum(b[k] < a[k] for a, b in zip(result["full"], result["fold"], strict=True))
        for k in ("ms", "peak", "extra")
    }
    return {"rows": result, "wins": wins, "strict": all(v == 3 for v in wins.values())}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stage = sys.argv[1]
    if stage == "trial":
        out = trial(sys.argv[2])
    elif stage == "measure":
        out = measure()
    elif stage == "check":
        out = check(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise ValueError("Unknown operation")
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
