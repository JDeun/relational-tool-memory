"""R1639. Read R1114 matrices on frozen R1635 trajectory inputs without training."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_cause_mixture_train as base
import rtm_orientation_fit as orientation
import torch

fit, write, cross, BATCH, TIMES = (
    base.fit,
    base.write,
    base.cross,
    base.BATCH,
    base.TIMES,
)


HELD = "c70fca10632c10bfe7f0279fadac77f40abc58e91314ce403df599a196036aef"
FROZEN = {
    "olmo-1b": "dacb0d110c933b3abeb4181bc45a7bd8e1b606a9f47ca83b5f0651883595ad3f",
    "qwen-2b": "4b27c95adff7cef66f9f00eae216ce4769cc4188d276970f32ea70ee70f3ef59",
    "gemma-e2b": "72803c698137b12318ce2ef47fc33e9516590697b6da9d221011a6ce4d3f93cc",
}


def verify(data):
    assert set(data) == {"run", "sets", "source", "bridges"} and data["run"] == 1637
    assert len(data["sets"]) == 12 and all(
        set(row) == {"version", "before", "x"} for row in data["sets"]
    )
    assert write.projection.digest(data) == HELD


def frozen_matrix(args, device):
    assert write.hidden.sha256_file(args.trained) == FROZEN[args.model]
    raw = write.fresh.read(args.trained)
    assert (
        raw["model"] == args.model
        and raw["run"] == 1114
        and raw["inputs"] == base.TIMED
    )
    assert len(raw["loss"]) == 64 and raw["report"] == write.hidden.sha256_file(
        args.report
    )
    w = torch.tensor(raw["matrix"], device=device, dtype=torch.float32)
    assert (
        w.shape == (8, 8) and w.cpu().tolist() == raw["matrix"] and not w.requires_grad
    )
    return w


@torch.no_grad()
def run(args):
    assert not args.output.exists()
    data = write.fresh.read(args.data)
    verify(data)
    frozen = data["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(
            write.projection.reshape(bridge.projection[:, 16:32])
        )
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * (3 * BATCH))
    zero = torch.zeros(8, 8, device=runtime.device)

    def odds(m, d, w, active=True):
        return runtime.odds(batch, bridge, write.write(m, d, w, active))

    a, c = fit.inputs(data["sets"], runtime.device)
    prev, now, u = orientation.orient(a, c)
    assert len(prev) == 24576
    w = frozen_matrix(args, runtime.device)
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(args.model, "frozen", FROZEN[args.model], flush=True)
    assert w.isfinite().all() and w.norm() > 0

    @torch.no_grad()
    def read(a, c, w, active=True):
        m, d = fit.rotate(a, c)
        return odds(m, d, w, active).reshape(-1, 3)

    with torch.no_grad():
        outputs = []
        start = perf_counter()
        for n, (a, c) in enumerate(
            zip(prev.split(BATCH), now.split(BATCH), strict=True), 1
        ):
            outputs.append(torch.stack([read(a, c, zero), read(a, c, w)], 0))
            if n % 128 == 0:
                torch.cuda.synchronize()
                print(args.model, "held", n * BATCH, perf_counter() - start, flush=True)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        ref, learned = torch.cat(outputs, 1)
        assert ref.isfinite().all() and learned.isfinite().all()
        checks = {"first": float((learned[::64] - ref[::64]).abs().max())}
        points = (
            torch.arange(len(prev) // 64, device=runtime.device)[:, None] * 64
            + torch.tensor(TIMES, device=runtime.device)
        ).flatten()
        errors = []
        for idx in points.split(BATCH):
            a, c = prev[idx], now[idx]
            errors.append(
                torch.stack(
                    [
                        read(a, c, w, False) - read(a, c, zero, False),
                        read(a, c, w) - learned[idx],
                        read(a, c, zero) - ref[idx],
                        read(a.roll(1, 1), c.roll(1, 1), w) - learned[idx].roll(1, 1),
                        read(c, c, w) - read(c, c, zero),
                    ]
                )
                .abs()
                .amax((1, 2))
            )
        diff = torch.stack(errors).amax(0).cpu().tolist()
        checks.update(
            zip(
                ("withdraw", "restore", "remove", "rotate", "currentOnly"),
                diff,
                strict=True,
            )
        )
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(
        not p.requires_grad and p.grad is None
        for model in (runtime.model, bridge)
        for p in model.parameters()
    )
    proof = {
        "run": 1639,
        "trained": FROZEN[args.model],
        "inputs": HELD,
        "orientation": u.to(torch.int8).cpu().tolist(),
        "model": args.model,
        "report": write.hidden.sha256_file(args.report),
        "trainSeconds": 0.0,
        "readSeconds": elapsed,
        "peakBytes": torch.cuda.max_memory_allocated(),
        "matrix": w.cpu().tolist(),
        "loss": [],
        "predictions": {
            "frozen": ref.cpu().tolist(),
            "learned": learned.cpu().tolist(),
        },
        "ordinary": ordinary,
        "checks": checks,
        "times": list(TIMES),
        "checkRows": len(points),
    }
    write.fresh.write(args.output, proof)
    print(args.model, "complete", checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)
