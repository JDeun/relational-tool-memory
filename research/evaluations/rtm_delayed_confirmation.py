"""R751. Delay the confirmation until after the memory has passed through the model."""

import argparse
from pathlib import Path

import numpy as np
import rtm_relation_subspace as probe
import rtm_retrieval_trial as ret
import torch

from rtm_model.revision_evidence import digest

b, trial = ret.b, ret.trial


def normalize(mass, point):
    assert point in (1, 2, 3)
    order = [0, point] + [k for k in (1, 2, 3) if k != point]
    index = [sum(((mask >> j) & 1) << bit for j, bit in enumerate(order)) for mask in range(16)]
    return mass[index]


def conditional(memory):
    p = memory.new_tensor([0.99 if k & 2 else 0.01 for k in range(16)])
    joint = torch.stack([memory * (1 - p), memory * p])
    return joint[:, 1::2].sum(1) / joint.sum(1)


def collect(runs, weights):
    file = Path(f"research/results/rtm-autoresearch-{runs[0]}-budget-evidence.json.gz")
    archive = b.fresh.read(file)
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    data = sealed["data"]
    out = []
    for j, run in enumerate(runs):
        trial.select_fixture(run)
        groups = data["groups"][str(run)]
        if runs == b.RETRIEVAL:
            priors = {(s["split"], s["group"]): ret.histories(weights, s, None) for s in groups}
        for n, s in enumerate(groups):
            start = j * 1024 + n * 64
            cases = data["cases"][start : start + 64]
            split, g = s["split"], s["group"]
            source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=runs == b.RETRIEVAL)
            first, prior, rows = inputs
            if runs == b.RETRIEVAL:
                origin = priors[split, (g + 3) % 8][1] if cases[0]["swapped"] else priors[split, g][0]
                first = torch.lerp(prior, origin, 0.5)
            state = ret.rel.learn.FIXED(first, prior)
            selected = ret.rel.schedule(inputs)
            assert selected == [i for i, c in enumerate(cases) if c["selected"]]
            for i, (obs, base, point, witness) in enumerate(rows):
                before = state.observe(obs, base)
                reply = None
                if i in selected:
                    memory = normalize(before, point)
                    targets = conditional(memory)
                    c = cases[i]
                    reply = ret.rel.checks.read(source, i, "degraded")
                    assert abs(float(targets[reply]) - c["direct"]["gain"]) < 1e-10
                    out.append(
                        {
                            "row": (c["ctx"], memory.tolist(), 0.5),
                            "reply": reply,
                            "targets": targets.tolist(),
                            "novel": c["novel"],
                            "ref": (run, n, i),
                        }
                    )
                after = state.finish(point, witness, reply)[0]
                torch.testing.assert_close(after, first.new_tensor(cases[i]["memory"]), rtol=0, atol=1e-10)
    assert len(out) == 256
    return out


def examples():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    return collect(b.NOISY, weights) + collect(b.RETRIEVAL, weights)


def labels(test):
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-747-budget-evidence.json.gz"))
    result = []
    for item in test:
        run, n, i = item["ref"]
        trial.select_fixture(run)
        scope = archive["sealed"]["data"]["groups"][str(run)][n]
        meta = scope["meta"]
        packet = archive["outcomes"][meta["name"]][i]
        result.append(trial.verified_outcome(meta, scope["rows"][i], packet, archive["seal"], scope["split"]))
    return np.asarray(result)


def decode(x, ctx, target, off=False):
    result = torch.full_like(target, torch.nan)
    train = torch.arange(len(x)) < 256
    for k in range(4):
        a, c = train & (ctx == k), ~train & (ctx == k)
        assert a.sum() >= 16
        for reply in range(2):
            center, scale, weights, bias = probe.fit(x[a], target[a, reply], "linear", 0.01)
            features = torch.zeros_like(x[c]) if off else x[c]
            result[c, reply] = (bias + ((features - center) / scale) @ weights).clamp(0, 1)
    assert torch.isfinite(result[256:]).all()
    return result[256:]


def compare(delta, novel):
    blocks = delta.reshape(2, 2, 8, 8).mean(-1)
    draw = np.random.default_rng(75101).integers(0, 2, (10000, 2, 2, 8))
    scores = blocks[np.arange(2)[None, :, None, None], draw, np.arange(8)].mean((1, 2, 3))
    ci = np.quantile(scores, [0.025, 0.975]).tolist()
    return {
        "gain": float(delta.mean()),
        "interval": ci,
        "novel": float(delta[novel].mean()),
        "pass": bool(delta.mean() >= 0.002 and ci[0] > 0 and delta[novel].mean() >= 0),
    }


def forecasts(samples, files):
    rows = [s["row"] for s in samples]
    test = samples[256:]
    ctx = torch.tensor([c for c, *_ in rows])
    raw = torch.tensor([m for _, m, _ in rows], dtype=torch.float64)
    target = torch.tensor([s["targets"] for s in samples], dtype=torch.float64)
    take = torch.arange(256), torch.tensor([s["reply"] for s in test])
    predictions = {
        "direct": target[256:][take],
        "before": raw[256:, 1::2].sum(1),
        "raw": decode(raw, ctx, target)[take],
    }
    proofs = {}
    for file in files:
        proof = b.fresh.read(file)
        name = proof["model"]
        assert name in probe.MODELS and name not in proofs
        assert digest(rows) == proof["input"] and proof["bridge"] == b.fresh.BRIDGES[674][name][1]
        assert proof["calibration"]["inputs"] == digest(probe.calibration_rows())
        assert abs(proof["geometry"]["targetFraction"] - 0.75) < 1e-6
        ordinary = proof["ordinary"].values()
        clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
        proofs[name] = {"sha256": probe.hidden.sha256_file(file), "preserved": clean}
        anchor = torch.tensor(proof["anchors"], dtype=torch.float64)[ctx]
        for j, arm in enumerate(("random", "aligned")):
            x = torch.tensor(proof[arm], dtype=torch.float64) - anchor[:, 16 * j : 16 * j + 16]
            predictions[name + "/" + arm] = decode(x, ctx, target)[take]
            if j:
                predictions[name + "/off"] = decode(x, ctx, target, True)[take]
    return predictions, proofs


def audit(samples, files):
    predictions, proofs = forecasts(samples, files)
    test = samples[256:]
    observed = labels(test)
    novel = np.asarray([s["novel"] for s in test])
    losses = {k: (p.numpy() - observed) ** 2 for k, p in predictions.items()}
    fidelity = {k: float((p - predictions["direct"]).square().mean()) for k, p in predictions.items()}
    for name, meta in proofs.items():
        old, new = name + "/random", name + "/aligned"
        meta["retain"] = bool(
            meta["preserved"]
            and fidelity[new] <= 0.9 * fidelity[old]
            and losses[new].mean() <= losses[old].mean() + 0.0005
        )
        meta["comparisons"] = {
            k: compare(losses[k] - losses[new], novel) for k in ("direct", "raw", name + "/off", "before")
        }
        meta["internalPass"] = meta["preserved"] and all(
            meta["comparisons"][k]["pass"] for k in ("direct", "raw", name + "/off")
        )
    return {
        "run": 751,
        "train": 256,
        "test": 256,
        "readout": proofs,
        "mse": fidelity,
        "retain": sum(m["retain"] for m in proofs.values()) >= 2,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "audit"))
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    samples = examples()
    if args.mode == "prepare":
        assert len(args.files) == 1
        b.fresh.write(args.files[0], {"rows": [s["row"] for s in samples]})
    else:
        assert len(args.files) == 3
        probe.hidden.print_report(audit(samples, args.files))


if __name__ == "__main__":
    main()
