"""R908 GB10. Read a frozen R903 or R906 write and its paired removal over 64 steps."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_pair_write_train as train
import torch

write, cross, BATCH = train.write, train.cross, train.BATCH


@torch.no_grad()
def run(args):
    source = write.fresh.read(args.data)
    key = write.projection.digest(source)
    assert key == args.digest and source["run"] == 908 and not args.output.exists()
    assert set(source) == {"sets", "run", "from", "fixed"}
    assert source["from"] in (903, 906)
    data = source["sets"]
    assert [r["version"] for r in data] == [
        *range(827, 831),
        *range(848, 852),
        *range(886, 890),
    ]
    assert all(set(d) == {"x", "version"} for d in data)
    frozen = source["fixed"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["report"] == write.hidden.sha256_file(args.report)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    bridge.projection[:, 16:32].copy_(
        write.projection.reshape(bridge.projection[:, 16:32])
    )
    w = torch.tensor(frozen["matrix"], device=runtime.device, dtype=torch.float32)
    assert w.shape == (8, 8) and w.isfinite().all()
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    held, change = train.tensors(data, runtime.device)
    assert len(held) == 24576 and not change[::64].any()
    zero = torch.zeros_like(w)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    outputs = []
    for n, (a, c) in enumerate(
        zip(held.split(BATCH), change.split(BATCH), strict=True), 1
    ):
        pair = [
            runtime.odds(batch, bridge, write.write(a, c, m, True)).sigmoid()
            for m in (zero, w)
        ]
        outputs.append(torch.stack([*pair, pair[1] - pair[0]], -1))
        if n % 128 == 0:
            torch.cuda.synchronize()
            print(args.model, n * BATCH, perf_counter() - start, flush=True)
    values = torch.cat(outputs)
    torch.cuda.synchronize()
    assert values.isfinite().all() and not values[::64, 2].any()
    result = {
        "run": 908,
        "from": source["from"],
        "model": args.model,
        "inputs": key,
        "seconds": perf_counter() - start,
        "peakBytes": torch.cuda.max_memory_allocated(),
        "predictions": {
            name: value.cpu().tolist()
            for name, value in zip(
                ("frozen", "learned", "residual"), values.T, strict=True
            )
        },
    }
    write.fresh.write(args.output, result)
    print(args.model, "complete", result["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", required=True)
    parser.add_argument("--digest", required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
