"""R8738/39. Repeat the same orders with three different reuse distances."""

import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memodayorder_data as data
from rtm_repair_memodaybytes_meter import measure
from rtm_repair_memodaybytes_run import lexical, neural, stream
from rtm_repair_memodaybytes_sql import Front
from rtm_repair_memodaysubject_swap import _exchange


def disabled(tail, tok):
    from rtm_repair_memodayfresh_run import encode

    def build(lines):
        n = len(lines)
        scores = encode(tail, tok, lines + [_exchange(line) for line in lines], "cuda")[
            "logits"
        ][:, :2]
        return {"ablation": ((scores[:n] + scores[n:]) / 2).cpu()}

    def choose(state, signs, dates):
        return dates[np.arange(len(dates)), state["ablation"].argmax(-1).numpy()]

    return build, choose


def chronological(public, ep, reader, k, device):
    with Front(public, ep) as front:
        warm, _ = stream(front, public, data.LIMIT, *reader)
        for j in range(4):
            warm(j)
        del warm
        gc.collect()
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()
        step, ledger = stream(front, public, data.LIMIT, *reader)
        idx = (public["visits"][k] @ np.array([32, 1])).tolist()
        timed = measure(lambda t: step(idx[t]), len(idx), device)
        if ledger["calls"].sum() != 4352 or ledger["commits"].sum() != 1152:
            raise ValueError("Changed evidence budget")
        return {**timed, **{key: values[idx] for key, values in ledger.items()}}


def worker(name, path, root, out, arm):
    start = perf_counter()
    public, ep = [
        data.io.load(root / data.file(n, label).name, data.PINS[n])
        for n, label in ((8736, "data"), (8737, "extra"))
    ]
    j = data.MODELS.index(name)
    if arm == "text":
        reader = lexical(public, ep)
        info = {"device": "cpu"}
    else:
        import rtm_failure_log_read as checkpoint
        import torch
        from rtm_repair_memodaycontext_run import make_tail
        from rtm_repair_memodaypair_run import REVISIONS

        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision("highest")
        net, tok, rev, mapped = checkpoint.reader(name, path, out)
        if (
            net.training
            or any(t.requires_grad for t in net.parameters())
            or rev != REVISIONS[j]
        ):
            raise ValueError("Unexpected checkpoint")
        net.to("cuda")
        versions = [t._version for t in net.parameters()]
        tail = make_tail(net, tok)
        reader = (
            disabled(tail, tok)
            if arm == "disabled"
            else neural(tail, tok, ep, name, arm)
        )
        torch.cuda.synchronize()
        info = {
            "device": "cuda",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name(),
        }

    ready = perf_counter() - start
    results = {}
    for k in [0, 1, 2] if j == 0 else [2, 1, 0]:
        results[k] = chronological(public, ep, reader, k, info["device"])
        print(name, arm, k, "completed", flush=True)
    if arm == "text":
        if "torch" in sys.modules:
            raise ValueError("Torch in CPU worker")
    elif versions != [t._version for t in net.parameters()]:
        raise ValueError("Changed checkpoint")
    arrays = {key: np.stack([results[k][key] for k in range(3)]) for key in results[0]}
    np.savez(out / "arm.npz", **arrays, setupS=np.asarray(ready))
    (out / "arm.json").write_text(json.dumps(info))


def run(name, path, root, out):
    n = 8738 + data.MODELS.index(name)
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    times = perf_counter()
    branches = []
    devices = []
    for arm in data.ARMS:
        with tempfile.TemporaryDirectory(dir=out) as temporary:
            worker_out = Path(temporary)
            # Preserve the inherited coordinator lock through the worker.
            subprocess.run(
                [sys.executable, __file__, name, str(path), str(root), temporary, arm],
                check=True,
                close_fds=False,
            )
            with np.load(worker_out / "arm.npz", allow_pickle=False) as ans:
                branches.append(dict(ans))
            devices.append(json.loads((worker_out / "arm.json").read_text()))
    raw = {key: np.stack([v[key] for v in branches]) for key in branches[0]}
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Nonfinite measurements")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8736], data.PINS[8737]],
            "name": name,
            "seconds": perf_counter() - times,
            "arms": data.ARMS,
            "orders": data.ORDERS,
            "limit": data.LIMIT,
            "workers": devices,
            "layout": "One worker per method. Three reuse distances. All per-batch outputs are chronological. Cumulative cache counters, per-batch SQL reads and updated rows. Missing energy is -1.",
        },
        raw,
    )


if __name__ == "__main__":
    args = (sys.argv[1], *(Path(s) for s in sys.argv[2:5]))
    if len(sys.argv) == 5:
        run(*args)
    elif len(sys.argv) == 6 and sys.argv[5] in data.ARMS:
        worker(*args, sys.argv[5])
    else:
        raise ValueError("Unexpected worker arguments")
