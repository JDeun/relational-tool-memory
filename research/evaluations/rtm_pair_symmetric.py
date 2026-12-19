"""R868/877/885. Compare a symmetric posterior or a pair of time-ordered states."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_pair_write_train as train
import torch

write, cross, BATCH = train.write, train.cross, train.BATCH


def symmetric(x):
    assert x.shape[-1] == 16
    q = x[..., 8:]
    assert np.isfinite(q).all() and (q >= 0).all()
    np.testing.assert_allclose(q.sum(-1), 0.5, rtol=0, atol=1e-12)
    pq = q[..., [2, 3, 0, 1, 6, 7, 4, 5]]
    assert not np.any(q * pq)
    assert np.all(np.isclose(q[..., [2, 3, 6, 7]].sum(-1)[..., None], [0, 0.5], rtol=0, atol=1e-12).any(-1))
    return np.concatenate([0.5 * (q + pq), q], -1)


def encode(rows):
    return [{"x": symmetric(np.asarray(r["x"])).tolist()} for r in rows]


def run(args):
    source = write.fresh.read(args.data)
    data = source["sets"]
    assert [r["version"] for r in data] == [803, 806, 820, 825, 827, 828, 829, 830, 848, 849, 850, 851]
    assert all(set(r) == {"x", "version"} for r in data[4:])
    version = getattr(args, "trial", 868)
    assert version in (868, 877, 885)
    assert source.get("trial", 868) == (877 if version == 885 else version)
    if version == 885:
        assert args.model == "gemma-e2b"
        assert write.projection.digest(source) == "cbee5f812dc53816693def1c207be64ddb9a552419d69143125d9b1178119380"
        assert (
            write.hidden.sha256_file(args.report) == "ce9cbe2ef9960e5a214aab201c5a0ac1134e4efaacf15eaac34504c171b20b74"
        )
        frozen = {
            "bridge": "7c26ea36057040c4873a0d3801f84ebbea28a1deab2a42c12f154a67f7594f04",
            "layer": "model.language_model.layers.16",
            "public": "fb937446fdb060f2f3c6a5f3d2e656675a8c943fa390ce9f413618f7779a2217",
        }
    else:
        frozen = source["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(write.projection.reshape(bridge.projection[:, 16:32]))
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    active = encode(data) if version == 868 else data
    m, d = train.tensors(active[:4], runtime.device)
    y = train.labels(data[:4], runtime.device)
    held, change = train.tensors(active[4:], runtime.device)
    history, _ = train.tensors(data[4:], runtime.device)
    zero = torch.zeros(8, 8, device=runtime.device)

    def odds(mem, delta, w):
        return runtime.odds(batch, bridge, write.write(mem, delta, w, True))

    def objective(mem, delta, w):
        with torch.no_grad():
            ref = odds(mem, delta, zero).sigmoid()
        return train.combine(train.direct(mem, delta, zero), odds(mem, delta, w).sigmoid(), ref)

    @torch.no_grad()
    def read(w, active=True):
        mem, delta = (held, change) if active else (history, torch.zeros_like(change))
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
    base = train.direct(held, change, zero)
    original = train.direct(history, change, zero, False)
    outputs = {
        "base": base,
        "prior": original,
        "internal": learned.sigmoid(),
        "frozen": ref.sigmoid(),
        "anchored": train.combine(base, learned.sigmoid(), ref.sigmoid()),
        "removed": train.combine(base, removed.sigmoid(), ref.sigmoid()),
        "restored": train.combine(base, restored.sigmoid(), ref.sigmoid()),
        "retracted": train.combine(original, withdrawn.sigmoid(), prior.sigmoid()),
    }
    with torch.no_grad():
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(not p.requires_grad and p.grad is None for model in (runtime.model, bridge) for p in model.parameters())
    proof = {
        "run": version,
        **({"bridgeConfig": frozen, "report": write.hidden.sha256_file(args.report)} if version == 885 else {}),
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
    parser.add_argument("--trial", type=int, choices=(868, 877, 885), default=868)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
