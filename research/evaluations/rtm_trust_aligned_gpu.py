"""R1215. Read frozen R1041 writes at eight policy-specific checkpoints per path."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_age_fit as fit
import torch

train = fit.base.train
write, cross, BATCH = train.write, train.cross, train.BATCH
DIGEST = "16de32c5eb4f1b437df49a848c6fe0f6f37d2f8c915e1474878a7669fda1b7ea"
TRAINING = "394a2f80f0cdbe605aa98dced737de7a2f2c45b84186fb9b49f37ce688fd9e06"


def run(args):
    source = write.fresh.read(args.data)
    assert source["run"] == 1213 and not args.output.exists()
    assert set(source["held"]) == {"x"} and write.projection.digest(source) == DIGEST
    frozen = source["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(
            write.projection.reshape(bridge.projection[:, 16:32])
        )
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    held, change, _ = fit.inputs(source["held"]["x"], runtime.device)
    assert len(held) == 1024 and not change[::8].any()
    zero = torch.zeros(8, 8, device=runtime.device)

    trained = write.fresh.read(args.trained)
    assert trained["run"] == 1041 and trained["model"] == args.model
    assert trained["inputs"] == TRAINING and trained[
        "report"
    ] == write.hidden.sha256_file(args.report)
    assert len(trained["trainingLoss"]) == 512
    w = torch.tensor(trained["matrix"], device=runtime.device, dtype=torch.float32)
    assert w.shape == (8, 8) and w.isfinite().all() and w.count_nonzero() > 0
    assert w.cpu().tolist() == trained["matrix"]

    @torch.no_grad()
    def read(w, active=True, repeat=False):
        mem, delta = (held, change) if active else (held, torch.zeros_like(change))
        if repeat:
            mem = held.clone()
            mem[:, 16:24] = mem[:, 24:32]
            delta = mem[:, 24:32] - mem[:, 16:24]
        return torch.cat(
            [
                runtime.odds(batch, bridge, write.write(a, c, w, active))
                for a, c in zip(mem.split(BATCH), delta.split(BATCH), strict=True)
            ]
        )

    with torch.no_grad():
        before = list(
            cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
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
    same_ref = read(zero, repeat=True)
    same = read(w, repeat=True)

    outputs = {
        "prior": prior.sigmoid(),
        "withdrawn": withdrawn.sigmoid(),
        "currentOnly": same.sigmoid() - same_ref.sigmoid(),
        "frozen": ref.sigmoid(),
        "learned": learned.sigmoid(),
        "residual": learned.sigmoid() - ref.sigmoid(),
        "removed": removed.sigmoid() - ref.sigmoid(),
        "restored": restored.sigmoid() - ref.sigmoid(),
        "retracted": withdrawn.sigmoid() - prior.sigmoid(),
    }
    with torch.no_grad():
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(
        not p.requires_grad and p.grad is None
        for model in (runtime.model, bridge)
        for p in model.parameters()
    )
    proof = {
        "run": 1215,
        "trained": write.hidden.sha256_file(args.trained),
        "report": write.hidden.sha256_file(args.report),
        "model": args.model,
        "inputs": write.projection.digest(source),
        "ordinary": ordinary,
        "predictions": {k: v.cpu().tolist() for k, v in outputs.items()},
        "peakBytes": torch.cuda.max_memory_allocated(),
        "readSeconds": elapsed,
        "trainSeconds": 0,
        "matrix": w.cpu().tolist(),
        "first": float((learned[::8] - ref[::8]).abs().max()),
        "same": float((same - same_ref).abs().max()),
        "withdraw": float((prior - withdrawn).abs().max()),
        "restore": float((learned - restored).abs().max()),
        "remove": float((ref - removed).abs().max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, proof["withdraw"], proof["restore"], proof["remove"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True
    )
    for k in ("checkpoint", "bridge", "report", "public", "data", "trained", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
