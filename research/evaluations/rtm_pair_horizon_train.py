"""R894. Estimate verification benefit using the change in the frozen model's output."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_pair_write_train as train
import torch

write, cross, BATCH = train.write, train.cross, train.BATCH


def run(args):
    source = write.fresh.read(args.data)
    data = source["sets"]
    assert source["run"] == 894 and not args.output.exists()
    assert [d["version"] for d in data] == [803, 806, 820, 825, *range(827, 831), *range(848, 852), *range(886, 890)]
    assert all(set(d) == {"x", "version"} for d in data[4:])
    frozen = source["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(write.projection.reshape(bridge.projection[:, 16:32]))
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    m, d = train.tensors(data[:4], runtime.device)
    y = train.labels(data[:4], runtime.device)
    held, change = train.tensors(data[4:], runtime.device)
    zero = torch.zeros(8, 8, device=runtime.device)

    def odds(mem, delta, w):
        return runtime.odds(batch, bridge, write.write(mem, delta, w, True))

    def objective(mem, delta, w):
        with torch.no_grad():
            ref = odds(mem, delta, zero).sigmoid()
        return odds(mem, delta, w).sigmoid() - ref

    @torch.no_grad()
    def read(w, active=True):
        mem, delta = (held, change) if active else (held, torch.zeros_like(change))
        return torch.cat(
            [
                runtime.odds(batch, bridge, write.write(a, c, w, active))
                for a, c in zip(mem.split(BATCH), delta.split(BATCH), strict=True)
            ]
        )

    with torch.no_grad():
        before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    w, loss = train.train(objective, m, d, y)
    torch.cuda.synchronize()
    training = perf_counter() - start
    print(args.model, "trained", training, flush=True)
    start = perf_counter()
    ref = read(zero)
    learned = read(w)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    print(args.model, "paired", elapsed, flush=True)
    prior = read(zero, False)
    withdrawn = read(w, False)
    restored = read(w)
    removed = read(zero)
    outputs = {
        "residual": learned.sigmoid() - ref.sigmoid(),
        "removed": removed.sigmoid() - ref.sigmoid(),
        "restored": restored.sigmoid() - ref.sigmoid(),
        "retracted": withdrawn.sigmoid() - prior.sigmoid(),
    }
    with torch.no_grad():
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(not p.requires_grad and p.grad is None for model in (runtime.model, bridge) for p in model.parameters())
    proof = {
        "run": 894,
        "report": write.hidden.sha256_file(args.report),
        "model": args.model,
        "inputs": write.projection.digest(source),
        "ordinary": ordinary,
        "predictions": {k: v.cpu().tolist() for k, v in outputs.items()},
        "peakBytes": torch.cuda.max_memory_allocated(),
        "readSeconds": elapsed,
        "trainSeconds": training,
        "matrix": w.cpu().tolist(),
        "trainingLoss": loss,
        "withdraw": float((prior - withdrawn).abs().max()),
        "restore": float((learned - restored).abs().max()),
        "remove": float((ref - removed).abs().max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, proof["withdraw"], proof["restore"], proof["remove"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
