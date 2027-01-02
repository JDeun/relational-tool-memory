"""R932. Frozen final R922 matrices, with chronological and exhaustive paired reads."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_recheck_internal_train as train
import torch

write, BATCH = train.write, train.BATCH


@torch.no_grad()
def run(args):
    source = write.fresh.read(args.data)
    assert source["run"] == 932 and not args.output.exists()
    assert write.projection.digest(source) == args.digest
    assert set(source["held"]) == {"x", "margin"}
    fixed = source["fixed"][args.model]
    for k in ("bridge", "report", "public"):
        assert write.hidden.sha256_file(getattr(args, k)) == fixed[k]
    runtime, bridge = write.hidden.load_runtime(args)
    assert runtime.layer_path == fixed["layer"]
    bridge.projection[:, 16:32].copy_(
        write.projection.reshape(bridge.projection[:, 16:32])
    )
    batch = runtime.batch([train.cross.tool_prompt(0)] * BATCH)
    m, d = train.fit.tensors(source["held"]["x"], runtime.device)
    margins = source["held"]["margin"]
    assert (
        len(m) == 3456
        and len(margins) == 128
        and all(len(row) == 27 for row in margins)
    )
    w = torch.tensor(fixed["matrix"], dtype=torch.float32, device=runtime.device)
    assert w.shape == (8, 8) and w.isfinite().all() and w.norm() > 0
    zero = torch.zeros_like(w)

    def paired(a, c):
        def probability(weight):
            return runtime.odds(
                batch, bridge, write.write(a, c, weight, True)
            ).sigmoid()

        ref = probability(zero)
        active = probability(w)
        return torch.stack([ref, active, active - ref], -1)

    def query(ids):
        padded = ids + [ids[-1]] * (-len(ids) % BATCH)
        values = [
            paired(m[ix], d[ix])
            for ix in torch.tensor(padded, device=m.device).split(BATCH)
        ]
        return torch.cat(values)[: len(ids), 2].cpu().tolist()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    pairs, trace = train.sequential(margins, query)
    elapsed = perf_counter() - start
    start = perf_counter()
    full = torch.cat(
        [paired(a, c) for a, c in zip(m.split(BATCH), d.split(BATCH), strict=True)]
    ).cpu()
    seconds = perf_counter() - start
    assert full.shape == (3456, 3) and full.isfinite().all()
    outputs = {
        "run": 932,
        "inputs": args.digest,
        "model": args.model,
        "pairs": pairs,
        "trace": trace,
        "outputs": full.tolist(),
        "seconds": seconds,
        "prefixSeconds": elapsed,
        "peakBytes": torch.cuda.max_memory_allocated(),
    }
    write.fresh.write(args.output, outputs)
    print(args.model, elapsed, seconds, len(trace), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--digest", required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
