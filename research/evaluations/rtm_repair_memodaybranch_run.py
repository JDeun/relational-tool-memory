"""R8745/6. Role memory in a genuine transformer prefix cache."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaybranch_data as data
import torch
from rtm_repair_memodaybranch_live import direct, trial
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaypair_run import REVISIONS, clock


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    records = []
    samples = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack) if device == "cuda" else (None, None)
        if cuda:
            cuda.reset_peak_memory_stats()
        start = clock(device)
        before = _energy(meter) if meter is not None else -1
        for i in range(64):
            bit = int(ep["choice"][i])
            args = (name, tail, tok, i, bit, obs["future"][i], device)
            record = trial(*args, tuple(range(7)))
            records.append(record)
            if i % 8 == 0:
                controls = (1 + bit, 3 + bit, 0)
                single = {}
                for j in np.roll(np.arange(3), i // 8):
                    single[j] = trial(*args, (controls[j],))
                samples.append(
                    {
                        k: np.stack([single[j][k] for j in range(3)])
                        for k in ("scores", "timing")
                    }
                )
                print("prefix", name, i, flush=True)
        elapsed = clock(device) - start
        after = _energy(meter) if meter is not None else -1
        peak = cuda.max_memory_allocated() if cuda else 0
    returned, micros = direct(obs["future"], ep["choice"])
    return {
        **{k: np.stack([v[k] for v in records]) for k in records[0]},
        "singleTiming": np.stack([v["timing"] for v in samples]),
        "singleScores": np.stack([v["scores"][:, 0] for v in samples]),
        "mJ": np.array([before, after]),
        "peak": np.asarray(peak),
        "durationS": np.asarray(elapsed),
        "direct": returned,
        "directUs": micros,
    }


def run(
    name,
    path,
    root,
    out,
    device="cuda",
    *,
    study=data,
    base=8743,
    capture=collect,
    layout=None,
    block=1,
):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    i = study.MODELS.index(name)
    n = base + 2 + i
    dest = out / study.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    obs, ep = [
        study.io.load(root / study.file(k, label).name, study.PINS[k])
        for k, label in ((base, "data"), (base + 1, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != REVISIONS[i]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = make_tail(net, tok)
    versions = [t._version for t in net.parameters()]
    raw = capture(name, tail, tok, obs, ep, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed checkpoint or nonfinite measurement")
    study.io.save(
        dest,
        {
            "run": n,
            "registration": study.REG,
            "sources": [study.PINS[base], study.PINS[base + 1]],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "arms": study.ARMS,
            "block": block(net) if callable(block) else block,
            "ids": tail.ids.tolist(),
            "layout": layout
            or "Policy by arm by four unseen orders and arithmetic by eight dates. Timing in ms: prefill then copy/read per suffix. Singles are chosen, explicit, off. Aggregate energy includes diagnostics.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
