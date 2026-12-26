"""R848–851. Read-only prediction with R843 coefficients before any target execution."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_pair_write_train as train
import torch

write, cross, BATCH = train.write, train.cross, train.BATCH


@torch.no_grad()
def predict(args):
    source = write.fresh.read(args.data)
    data = source["sets"]
    assert [d["version"] for d in data] == [848, 849, 850, 851]
    assert all(set(d) == {"version", "novel", "x"} for d in data)
    frozen = source["frozen"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    bridge.projection[:, 16:32].copy_(write.projection.reshape(bridge.projection[:, 16:32]))
    public = json.loads(args.public.read_bytes())["public"]
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    m, d = train.tensors(data, runtime.device)
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    w = torch.tensor(frozen["matrices"]["internal"], device=runtime.device, dtype=torch.float32)
    zero = torch.zeros_like(w)

    def read(matrix, active):
        return torch.cat(
            [
                runtime.odds(batch, bridge, write.write(a, c, matrix, active))
                for a, c in zip(m.split(BATCH), d.split(BATCH), strict=True)
            ]
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    ref = read(zero, True)
    learned = read(w, True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    print("paired read", elapsed, peak, flush=True)
    prior = read(zero, False)
    withdrawn = read(w, False)
    restored = read(w, True)
    removed = read(zero, True)
    base = train.direct(m, d, zero)
    original = train.direct(m, d, zero, False)
    outputs = {
        "base": base,
        "prior": original,
        "internal": learned.sigmoid(),
        "frozen": ref.sigmoid(),
        "removed": train.combine(base, removed.sigmoid(), ref.sigmoid()),
        "anchored": train.combine(base, learned.sigmoid(), ref.sigmoid()),
        "retracted": train.combine(original, withdrawn.sigmoid(), prior.sigmoid()),
        "restored": train.combine(base, restored.sigmoid(), ref.sigmoid()),
    }
    after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    proof = {
        "model": args.model,
        "inputs": write.projection.digest(source),
        "ordinary": ordinary,
        "predictions": {k: v.cpu().tolist() for k, v in outputs.items()},
        "peakBytes": peak,
        "readSeconds": elapsed,
        "withdraw": float((prior - withdrawn).abs().max()),
        "restore": float((learned - restored).abs().max()),
        "remove": float((removed - ref).abs().max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, proof["withdraw"], proof["restore"], proof["remove"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=("olmo-1b", "qwen-2b"), required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    predict(parser.parse_args())
