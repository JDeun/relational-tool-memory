"""R744. Paired, marginal-preserving relation probes of the frozen bridge."""

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

import rtm_cross_backbone_evaluation as cross
import rtm_fresh_backbone_trial as fresh
import rtm_internal_readout as hidden
import torch
from rtm_bridge_geometry import geometry
from rtm_hidden_fidelity import fit

from rtm_model.revision_evidence import digest

MODELS = ("olmo-1b", "qwen-2b", "gemma-e2b")


def examples(seed):
    rng = random.Random(seed)
    data = []
    for j in range(256):
        p, q = rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75)
        magnitude = rng.uniform(0.06, 0.30)
        weights = [rng.random() for _ in range(4)]
        for d in (magnitude, -magnitude):
            mass = []
            for mask in range(16):
                probe = bool(mask & 2)
                conditional = q + (probe - p) * d
                mass.append(
                    weights[mask // 4]
                    / sum(weights)
                    * (p if probe else 1 - p)
                    * (conditional if mask & 1 else 1 - conditional)
                )
            assert min(mass) > 0 and abs(sum(mass) - 1) < 1e-12 and abs(sum(mass[1::2]) - q) < 1e-12
            assert abs(sum(mass[3::4]) / p - sum(mass[1::4]) / (1 - p) - d) < 1e-12
            data.append((j % 4, mass, q, d))
    rng.shuffle(data)
    return data


def dataset(calibrated=False):
    seed = 75000 if calibrated else 74400
    return examples(seed + 1) + examples(seed + 2)


def calibration_rows():
    return [(ctx, [0.75 / 16 + 0.25 * (i == k) for i in range(16)], 0.5) for ctx in range(4) for k in range(16)]


def calibrate(runtime, bridge):
    states = []

    def capture(_module, inputs):
        states.append(inputs[0][:, -1].cpu().double())

    with runtime.model.get_output_embeddings().register_forward_pre_hook(capture):
        cross.scores(runtime, calibration_rows(), 16, bridge)
    panel = torch.cat(states).reshape(4, 16, runtime.hidden_size)
    centered = (panel - panel.mean(1, keepdim=True)).flatten(0, 1)
    _, values, vh = torch.linalg.svd(centered, full_matrices=False)
    assert values[15] > 0
    basis = vh[:16].T.float().contiguous()
    return basis.to(runtime.device), {
        "inputs": digest(calibration_rows()),
        "singularValues": values.tolist(),
        "basis": basis.tolist(),
    }


def reshape(columns, fraction=0.75):
    w = columns.cpu().double()
    common = w.mean(1, keepdim=True)
    centered = w - common
    h = w.new_tensor([-1, 1] * 8) / 4
    u = torch.nn.functional.normalize(centered @ h, dim=0)
    basis = torch.linalg.qr(torch.stack((torch.ones_like(h), h), 1), mode="complete")[0][:, 2:]
    residual = centered @ basis
    left, values, right = torch.linalg.svd(residual - torch.outer(u, u @ residual), full_matrices=False)
    assert values.min() > 1e-10
    detail = left @ right @ basis.T
    change = fraction**0.5 * torch.outer(u, h) + ((1 - fraction) / 14) ** 0.5 * detail
    result = (common + centered.norm() * change).to(columns.dtype)
    assert torch.allclose(result.double().mean(1, keepdim=True), common, rtol=1e-6, atol=1e-7)
    assert abs(float(result.double().norm() / w.norm()) - 1) < 1e-6
    assert abs(geometry(result.double())["targetFraction"] - fraction) < 1e-6
    return result


@torch.inference_mode()
def infer(args):
    if args.delayed:
        assert args.calibrated
        data = fresh.read(args.delayed)
        assert set(data) == {"rows"} and len(data["rows"]) in ((256, 512, 768, 4096) if args.reuse else (512,))
        rows = data["rows"]
        for ctx, mass, value in rows:
            assert (
                ctx in range(4) and len(mass) == 16 and min(mass) >= 0 and abs(sum(mass) - 1) < 1e-10 and value == 0.5
            )
    else:
        rows = [(ctx, m, 0.5) for ctx, m, *_ in dataset(args.calibrated)]
    runtime, bridge = hidden.load_runtime(args)
    new = deepcopy(bridge)
    new.projection[:, 16:32].copy_(reshape(bridge.projection[:, 16:32]))
    public = json.loads(args.public.read_bytes())["public"]
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    proj = torch.randn(runtime.hidden_size, hidden.WIDTH, generator=torch.Generator().manual_seed(hidden.SEED))
    proj = (proj / runtime.hidden_size**0.5).to(runtime.device)
    states = []
    if args.calibrated:
        if args.reuse:
            assert args.delayed
            source = fresh.read(args.reuse)
            assert source["model"] == args.model and source["bridge"] == hidden.sha256_file(args.bridge)
            calibration = source["calibration"]
            assert calibration["inputs"] == digest(calibration_rows())
            basis = torch.tensor(calibration["basis"], dtype=torch.float32, device=runtime.device)
            assert basis.shape == (runtime.hidden_size, 16)
        else:
            basis, calibration = calibrate(runtime, new)
        proj = torch.cat([proj, basis], dim=1)

    def capture(_module, inputs):
        states.extend((inputs[0][:, -1].float() @ proj).cpu().tolist())

    with runtime.model.get_output_embeddings().register_forward_pre_hook(capture):
        cross.scores(runtime, [(ctx, [1 / 16] * 16, 0.5) for ctx in range(4)], 16)
        for adapter in (new,) if args.calibrated else (bridge, new):
            cross.scores(runtime, rows, 16, adapter)
    assert len(states) == 4 + len(rows) * (1 if args.calibrated else 2)
    after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    proof = {
        "model": args.model,
        "bridge": hidden.sha256_file(args.bridge),
        "public": hidden.sha256_file(args.public),
        "report": hidden.sha256_file(args.report),
        "input": digest(rows),
        "ordinary": ordinary,
        "geometry": geometry(new.projection[:, 16:32].cpu().double()),
    }
    if args.calibrated:
        proof.update(
            calibration=calibration,
            anchors=states[:4],
            random=[v[:16] for v in states[4:]],
            aligned=[v[16:] for v in states[4:]],
        )
    else:
        proof.update(anchors=states[:4], original=states[4:1028], balanced=states[1028:])
    fresh.write(args.output, proof)
    print(args.model, len(rows))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("infer")
    model.add_argument("--model", choices=MODELS, required=True)
    model.add_argument("--device", default="cuda")
    model.add_argument("--delayed", type=Path)
    model.add_argument("--reuse", type=Path)
    for key in ("checkpoint", "bridge", "report", "public", "output"):
        model.add_argument("--" + key, type=Path, required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("files", type=Path, nargs=3)
    for action in (model, audit):
        action.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "infer":
        infer(args)
    else:
        hidden.print_report(score(args.files, args.calibrated))


def recover(x, context, q, d):
    train = torch.arange(len(x)) < 512
    output = {}
    for key, target in (("q", q), ("d", d)):
        pred = torch.full_like(target, torch.nan)
        for k in range(4):
            a, b = (context == k) & train, (context == k) & ~train
            center, scale, coef, bias = fit(x[a], target[a], "linear", 0.01)
            pred[b] = bias + ((x[b] - center) / scale) @ coef
        assert torch.isfinite(pred[~train]).all()
        output[key + "MSE"] = float((pred[~train] - target[~train]).square().mean())
        if key == "d":
            output["signAccuracy"] = float(((pred[~train] * d[~train]).sign() + 1).mean() / 2)
    return output


def score(files, calibrated=False):
    data = dataset(calibrated)
    arms = ("random", "aligned") if calibrated else ("original", "balanced")
    contexts, masses, q, d = zip(*data, strict=True)
    memory, q, d = [torch.tensor(item, dtype=torch.float64) for item in (masses, q, d)]
    ctx = torch.tensor(contexts)
    table = {k: recover(x, ctx, q, d) for k, x in (("memory", memory), ("qOnly", q[:, None]))}
    passed = 0
    public = set()
    for file in files:
        row = fresh.read(file)
        name = row["model"]
        assert name in MODELS and name not in table
        assert row["bridge"] == fresh.BRIDGES[674][name][1]
        assert row["input"] == digest([(c, m, 0.5) for c, m, *_ in data])
        assert abs(row["geometry"]["targetFraction"] - 0.75) < 1e-6
        public.add(row["public"])
        base = torch.tensor(row["anchors"], dtype=torch.float64)[ctx]
        metrics = {}
        if calibrated:
            panel = row["calibration"]
            assert panel["inputs"] == digest(calibration_rows())
            basis = torch.tensor(panel["basis"], dtype=torch.float64)
            torch.testing.assert_close(basis.T @ basis, torch.eye(16, dtype=basis.dtype), rtol=0, atol=1e-6)
        for i, kind in enumerate(arms):
            anchor = base[:, 16 * i : 16 * i + 16] if calibrated else base
            x = torch.tensor(row[kind], dtype=torch.float64) - anchor
            assert x.shape == (1024, 16)
            metrics[kind] = recover(x, ctx, q, d)
        old, new = (metrics[k] for k in arms)
        ordinary = row["ordinary"].values()
        clean = sum(s["cases"] for s in ordinary) == 612 and all(s["maxLogitDelta"] == 0 for s in ordinary)
        ok = (
            clean
            and new["signAccuracy"] >= old["signAccuracy"] + 0.05
            and new["dMSE"] <= 0.9 * old["dMSE"]
            and new["qMSE"] <= old["qMSE"] + 0.0005
        )
        table[name] = {**metrics, "pass": ok, "ordinaryPreserved": clean, "sha256": hidden.sha256_file(file)}
        passed += ok
    assert len(public) == 1
    return {
        "run": 750 if calibrated else 744,
        "pairsPerSplit": 256,
        "results": table,
        "passed": passed,
        "advance": passed >= 2 and all(table[k]["ordinaryPreserved"] for k in MODELS),
    }


if __name__ == "__main__":
    main()
