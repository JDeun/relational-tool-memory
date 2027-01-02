"""R865. Frozen paired readouts before, during and after an invalid-content perturbation."""

import argparse
import json
from pathlib import Path

import rtm_pair_write_train as train
import torch

write, cross, BATCH = train.write, train.cross, train.BATCH


@torch.inference_mode()
def run(args):
    source = write.fresh.read(args.data)
    assert set(source) == {"original", "changed", "frozen"}
    frozen = source["frozen"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    bridge.projection[:, 16:32].copy_(write.projection.reshape(bridge.projection[:, 16:32]))
    public = json.loads(args.public.read_bytes())["public"]
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    w = torch.tensor(frozen["matrices"]["internal"], device=runtime.device, dtype=torch.float32)
    zero = torch.zeros_like(w)

    def read(key):
        mem, delta = train.tensors([{"x": source[key]}], runtime.device)
        assert len(mem) == 1024

        def logits(matrix):
            return torch.cat(
                [
                    runtime.odds(batch, bridge, write.write(m, d, matrix, True))
                    for m, d in zip(mem.split(BATCH), delta.split(BATCH), strict=True)
                ]
            )

        learned, ref = logits(w), logits(zero)
        pred = train.combine(train.direct(mem, delta, zero), learned.sigmoid(), ref.sigmoid())
        print(args.model, key, flush=True)
        return torch.stack([learned, ref, pred]).cpu()

    baseline = read("original")
    changed = read("changed")
    restored = read("original")
    after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    proof = {
        "model": args.model,
        "run": 865,
        "input": write.projection.digest(source),
        "ordinary": ordinary,
        "original": baseline.tolist(),
        "changed": changed.tolist(),
        "restored": restored.tolist(),
    }
    write.fresh.write(args.output, proof)
    print(args.model, "restoration", float((baseline - restored).abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=("olmo-1b", "qwen-2b"), required=True)
    for key in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
