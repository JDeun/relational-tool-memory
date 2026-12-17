"""R1226. Train a frozen-backbone trust write for downstream utility."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_age_fit as age
import rtm_trust_utility_fit as fit
import torch

write, cross = age.train.write, age.train.cross


def run(args):
    doc = write.fresh.read(args.data)
    assert not args.output.exists() and doc["run"] == 1224
    assert write.projection.digest(doc) == fit.DIGEST
    assert set(doc["held"]) == {"x"} and set(doc["train"]) == {
        "x",
        "order",
        "both",
        "read",
    }
    assert doc["grid"] == [i / 200 for i in range(-20, 21)]
    frozen = doc["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(
            write.projection.reshape(bridge.projection[:, 16:32])
        )
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * fit.BATCH)
    m, d, _ = age.inputs(doc["train"]["x"] + doc["held"]["x"], runtime.device)
    assert len(m) == 256
    zero = torch.zeros(8, 8, device=runtime.device)

    def read(w, i, mode="active"):
        sl = slice(i * fit.BATCH, (i + 1) * fit.BATCH) if isinstance(i, int) else i
        a, c = m[sl], d[sl]
        if mode == "single":
            a = a.clone()
            a[:, 16:24] = a[:, 24:32]
            c = a[:, 24:32] - a[:, 16:24]
        vector = write.write(a, c, w, mode != "withdraw")
        return runtime.odds(batch, bridge, vector).sigmoid()

    @torch.no_grad()
    def full(w, mode="active"):
        return torch.cat([read(w, i, mode) for i in range(8)])

    with torch.no_grad():
        before = list(
            cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.no_grad():
        reference = torch.cat([read(zero, i) for i in range(4)])

    def signal(w, i):
        assert i.shape == (fit.BATCH,) and i.min() >= 0 and i.max() < 128
        return read(w, i) - reference[i]

    w, loss = fit.fit(doc["train"], signal, runtime.device)
    torch.cuda.synchronize()
    training = perf_counter() - start
    print(args.model, "trained", training, flush=True)
    start = perf_counter()
    frozen = full(zero)
    learned = full(w)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    print(args.model, "paired", elapsed, flush=True)
    prior = full(zero, "withdraw")
    withdrawn = full(w, "withdraw")
    replay = full(w)
    off = full(zero)
    same = full(w, "single") - full(zero, "single")
    output = {
        "frozen": frozen,
        "learned": learned,
        "residual": learned - frozen,
        "removed": off - frozen,
        "retracted": withdrawn - prior,
        "prior": prior,
        "withdrawn": withdrawn,
        "currentOnly": same,
        "restored": replay - frozen,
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
        "run": 1226,
        "inputs": fit.DIGEST,
        "model": args.model,
        "report": write.hidden.sha256_file(args.report),
        "trainingLoss": loss,
        "matrix": w.cpu().tolist(),
        "predictions": {k: v.cpu().tolist() for k, v in output.items()},
        "ordinary": ordinary,
        "trainSeconds": training,
        "readSeconds": elapsed,
        "peakBytes": torch.cuda.max_memory_allocated(),
        "trainingRefDrift": float(abs(reference - frozen[:128]).max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, "complete", proof["trainingRefDrift"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True
    )
    for k in ("checkpoint", "report", "bridge", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
