"""R1083/1085. Apply the original R1075 matrix after one signed confirmation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_age_active_fit as fit
import torch

train = fit.train
write, cross, BATCH = train.write, train.cross, train.BATCH
DIGEST = "05bca1d1d588775a6b250cda7f69a75654c8c9a618fd5106640f7e1ca2c83adf"
PANEL = "a965ea81ac2475809edd6e9d48a78572c985967e8bf35523ea8d76c692c28569"
TRAINING = "e88b2c6c5dc88807f7437925f400e1d9a9e2ec2308ecc2160adccccf0dd1861d"


def run(args):
    fresh = getattr(args, "audit_panel", False)
    expected = PANEL if fresh else DIGEST
    source = write.fresh.read(args.data)
    assert (
        source["run"] == (1085 if fresh else 1081)
        and source["source"] == TRAINING
        and not args.output.exists()
    )
    assert set(source["held"]) == {"x"} and write.projection.digest(source) == expected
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
    assert len(held) == (16384 if fresh else 12288) and not change[::64].any()
    zero = torch.zeros(8, 8, device=runtime.device)

    trained = write.fresh.read(args.trained)
    assert trained["run"] == 1075 and trained["model"] == args.model
    assert trained["inputs"] == TRAINING and trained[
        "report"
    ] == write.hidden.sha256_file(args.report)
    assert len(trained["trainingLoss"]) == 512
    assert torch.isfinite(torch.tensor(trained["trainingLoss"])).all()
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
        "run": 1085 if fresh else 1083,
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
        "first": float((learned[::64] - ref[::64]).abs().max()),
        "same": float((same - same_ref).abs().max()),
        "withdraw": float((prior - withdrawn).abs().max()),
        "restore": float((learned - restored).abs().max()),
        "remove": float((ref - removed).abs().max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, proof["withdraw"], proof["restore"], proof["remove"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-panel", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True
    )
    for k in ("checkpoint", "bridge", "report", "public", "data", "trained", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
