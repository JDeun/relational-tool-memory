"""FOREFOOT. Change only prefix accumulation on a separately trained model."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_deckbeam as b
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_deckread import cache

SEED = 1533101
PATHS = ("dense", "stream", "bound", "streamBound", "direct", "mixed")
SCOPE = "request"


def stream(net, prefix):
    """Vectorize projections. Keep only a 3x2 running matrix per head."""
    taps = net.w[cache._MIX + "conv1d.weight"].shape[-1] - 1
    if prefix.ndim != 3 or not 1 <= taps <= prefix.shape[1]:
        raise ValueError("Incomplete prefix")
    _, packed, decay, beta = cache._project(net, prefix)
    windows = F.pad(packed, (0, 0, taps, 0)).unfold(1, taps + 1, 1)
    v, k, _ = cache._parts(net, windows)
    rows, t, m, n, f = v.shape
    state = k.new_zeros((rows, n, k.size(-1), f))
    keys = k.flatten(1, 2).transpose(0, 1).contiguous().unsqueeze(-1)
    targets = v.flatten(1, 2).transpose(0, 1).contiguous()
    gates = beta.reshape(rows, t * m, n, 1).transpose(0, 1).contiguous()
    forget = decay.exp()[..., None, None]
    for i in range(t):
        state.mul_(forget[:, i])
        for j in range(i * m, (i + 1) * m):
            key = keys[j]
            step = (targets[j] - (key * state).sum(-2)) * gates[j]
            state.addcmul_(key, step.unsqueeze(-2))
    return cache.Cache(packed[:, -taps:].clone(), state)


@contextmanager
def route(mode):
    # Process-local substitution only. The timing and full recurrence are unchanged.
    if mode in ("stream", "streamBound"):
        with patch.object(cache, "prepare", stream):
            yield "dense" if mode == "stream" else "bound"
    else:
        if mode not in PATHS:
            raise ValueError(mode)
        yield mode


def schedule():
    for i in range(3):
        for j in range(len(PATHS)):
            yield i, PATHS[(2 * i + j) % len(PATHS)]


def job(model, file, mode):
    with route(mode) as tag:
        return b.worker(model, file, SCOPE, tag)


def measure(model):
    b.require(sys.platform == "darwin", "RSS units")
    jobs = []
    with Path(model).open("rb") as f, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _, c, _ = b.setup(model)
        file = Path(tmp) / "full.npz"
        np.savez(file, **b.pack(b.generate(c)["full"]))
        for i, mode in schedule():
            x = json.loads(
                subprocess.check_output(
                    [sys.executable, __file__, "job", model, str(file), mode]
                )
            )
            jobs.append({"round": i, "mode": mode, "scope": SCOPE, **x})
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "warm": b.WARM,
        "batches": b.COUNT,
        "runs": jobs,
    }


def verify(model, file):
    raw = json.loads(Path(file).read_bytes())
    b.require(
        (raw["system"], raw["threads"], raw["warm"], raw["batches"])
        == ("Darwin", 1, 2, 24),
        "Runtime",
    )
    net, c, paths = b.setup(model)
    inputs = b.generate(c)
    scenes = b.law.scene(SEED, 1, ordinary=True)
    hashes = b.digest(b.pack(inputs["full"]))
    answer = {m: [] for m in PATHS}
    panels = {}
    max_error = 0
    for i, k in enumerate(b.law.PANELS):
        data, base = inputs["full"][i], inputs["tail"][i]
        x = data["x"][:, :-1]
        max_error = max(
            max_error,
            *(
                b.compare(a, z)
                for a, z in zip(stream(net, x), cache.prepare(net, x), strict=True)
            ),
        )
        v = scenes[k]
        e = b.cw.evidence(v)
        b.require(torch.equal(e.truth, base["table"]), "Truth")
        truth = b.cw.target(v.forced, e.truth[v.tools]) > 0
        ref = b.reference(net, c, v, base["mass"], base["table"][v.tools])
        panels[k] = {}
        for mode in PATHS:
            with route(mode) as tag:
                out, record = b.verify_batch(
                    net,
                    c,
                    paths,
                    data,
                    tag,
                    SCOPE,
                    base,
                    [None, ref],
                    [None, base["table"]],
                )
            max_error = max(max_error, record["maxError"])
            answer[mode].append(out)
            correct = out[0] == truth
            panels[k][mode] = {
                "hits": int(correct.sum()),
                "paired": int(correct.all(1).sum()),
                **record,
            }
    keys = {
        m: b.decisions_hash(torch.stack(rows[: b.WARM] + rows * (b.COUNT // 4)))
        for m, rows in answer.items()
    }
    timing = []
    for (i, m), z in zip(schedule(), raw["runs"], strict=True):
        b.require((i, m, SCOPE) == (z["round"], z["mode"], z["scope"]), "Order")
        b.require(
            z["input"] == hashes
            and z["model"] == b.sha(model)
            and z["decisions"] == keys[m],
            "Hashes",
        )
        row = b.metrics(z["totalNs"], z["batchesNs"], z["rssBytes"])
        b.require(all(z[a] == val for a, val in row.items()), "Summary")
        hits = sum(q[m]["hits"] for q in panels.values()) * (b.COUNT // 4)
        timing.append(
            {
                "round": i,
                "scope": SCOPE,
                "mode": m,
                "returnedCorrect": hits,
                "nsPerCorrect": z["totalNs"] / hits,
            }
        )
    return {
        "sealed": b.sha(file),
        "maxError": max_error,
        "panels": panels,
        "verified": len(timing),
        "timing": timing,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad(), patch.object(b.fit, "SEED", SEED):
        result = {
            "train": lambda: b.fit.trial(SEED),
            "job": job,
            "measure": measure,
            "check": verify,
        }[sys.argv[1]](*sys.argv[2:])
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
