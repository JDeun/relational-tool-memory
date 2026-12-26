"""R840/843. Fit the 64 coefficients of the update with optional direct anchoring."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_pair_write as write
import torch

BATCH = 32
SEED = 84001
cross = write.cross


def direct(memory, delta, matrix, active=True):
    vector = write.write(memory, delta, matrix, active)
    return (2 * vector[:, 25:32:2].sum(-1)).clamp(0, 1)


def combine(base, learned, frozen):
    return (base + (learned - frozen)).clamp(0, 1)


def train(fn, memory, delta, y):
    matrix = torch.zeros(8, 8, device=memory.device, requires_grad=True)
    optimizer = torch.optim.Adam([matrix], lr=0.01)
    generator = torch.Generator().manual_seed(SEED)
    trajectory = []
    for _ in range(2):
        for idx in torch.randperm(1024, generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            p = fn(memory[idx], delta[idx], matrix)
            loss = (p - y[idx]).square().mean()
            loss.backward()
            assert torch.isfinite(matrix.grad).all()
            trajectory.append(float(loss.detach()))
            optimizer.step()
    return matrix.detach(), trajectory


def tensors(data, device):
    x = torch.tensor([s["x"] for s in data], device=device, dtype=torch.float32).reshape(-1, 16)
    memory = cross.joint_hypothesis_vectors(x, torch.zeros(len(x), device=device))
    return memory, memory[:, 24:32] - memory[:, 16:24]


def labels(data, device):
    assert [s["version"] for s in data] == [803, 806, 820, 825]
    return torch.tensor([s["y"] for s in data], device=device, dtype=torch.float32).reshape(1024)


def run(args):
    data = write.fresh.read(args.data)["sets"]
    assert [s["version"] for s in data[4:]] == [827, 828, 829, 830]
    runtime, bridge = write.hidden.load_runtime(args)
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(write.projection.reshape(bridge.projection[:, 16:32]))
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    public = json.loads(args.public.read_bytes())["public"]
    m, d = tensors(data[:4], runtime.device)
    y = labels(data[:4], runtime.device)
    held, change = tensors(data[4:], runtime.device)
    zero = torch.zeros(8, 8, device=runtime.device)

    def internal(memory, delta, matrix):
        prob = runtime.odds(batch, bridge, write.write(memory, delta, matrix, True)).sigmoid()
        if not args.anchored:
            return prob
        with torch.no_grad():
            ref = runtime.odds(batch, bridge, write.write(memory, delta, zero, True)).sigmoid()
        return combine(direct(memory, delta, zero), prob, ref)

    @torch.no_grad()
    def read(matrix, active):
        return torch.cat(
            [
                runtime.odds(batch, bridge, write.write(a, c, matrix, active))
                for a, c in zip(held.split(BATCH), change.split(BATCH), strict=True)
            ]
        )

    with torch.no_grad():
        before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
        anchor = runtime.odds(batch).sigmoid().repeat(len(held) // BATCH)
        frozen = read(zero, True)
        prior = read(zero, False)
        if args.anchored:
            initial = read(zero, True)
    costs = {}
    matrices = {}
    losses = {}
    for name, fn in (("direct", direct), ("internal", internal)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        matrices[name], losses[name] = train(fn, m, d, y)
        torch.cuda.synchronize()
        costs[name] = {"trainSeconds": perf_counter() - start, "peakBytes": torch.cuda.max_memory_allocated()}
        print(name, costs[name], flush=True)
    with torch.no_grad():
        learned = read(matrices["internal"], True)
        withdrawn = read(matrices["internal"], False)
        restored = read(matrices["internal"], True)
        pred = {
            "prior": direct(held, change, zero, False),
            "base": direct(held, change, zero),
            "direct": direct(held, change, matrices["direct"]),
            "off": anchor,
            "frozen": frozen.sigmoid(),
            "withdrawn": withdrawn.sigmoid(),
            "internal": learned.sigmoid(),
        }
        if args.anchored:
            pred.update(
                {
                    "initial": combine(pred["base"], initial.sigmoid(), pred["frozen"]),
                    "anchored": combine(pred["base"], pred["internal"], pred["frozen"]),
                    "retracted": combine(pred["prior"], withdrawn.sigmoid(), prior.sigmoid()),
                    "restored": combine(pred["base"], restored.sigmoid(), pred["frozen"]),
                }
            )
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(not p.requires_grad and p.grad is None for model in (runtime.model, bridge) for p in model.parameters())
    proof = {
        "run": 843 if args.anchored else 840,
        "model": args.model,
        "layer": runtime.layer_path,
        "bridge": write.hidden.sha256_file(args.bridge),
        "inputs": write.projection.digest(data),
        "seed": SEED,
        "public": write.hidden.sha256_file(args.public),
        "ordinary": ordinary,
        "costs": costs,
        "matrices": {k: v.cpu().tolist() for k, v in matrices.items()},
        "trainingLoss": losses,
        "predictions": {k: v.cpu().tolist() for k, v in pred.items()},
        "withdraw": float((withdrawn - prior).abs().max()),
        "restore": float((learned - restored).abs().max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, proof["withdraw"], proof["restore"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=("olmo-1b", "qwen-2b"), required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
