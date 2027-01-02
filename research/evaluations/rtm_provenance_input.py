"""R762. Preserve the joint distribution and inject provenance separately."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_history_identity as identity
import rtm_relation_subspace as probe
import torch

from rtm_model.revision_evidence import digest

regime, b, trial = identity.regime, identity.b, identity.trial
ret, delayed = regime.ret, regime.delayed
ROOT = Path("research/results")


def dataset(*, components=None):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    archive = b.fresh.read(ROOT / "rtm-autoresearch-747-budget-evidence.json.gz")
    assert digest(archive["sealed"]) == archive["seal"]
    original = archive["sealed"]["data"]
    train = delayed.collect(b.RETRIEVAL, weights)
    rows = []
    labels = []
    for j, run in enumerate(b.RETRIEVAL):
        trial.select_fixture(run)
        scopes = original["groups"][str(run)]
        priors = {(s["split"], s["group"]): ret.histories(weights, s, None) for s in scopes}
        for n, s in enumerate(scopes):
            split, g = s["split"], s["group"]
            source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
            ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
            swap = original["cases"][1024 * j + 64 * n]["swapped"]
            first = priors[split, (g + 3) % 8][1] if swap else priors[split, g][0]
            _, before = regime.trace(first, weights.prior, inputs[2], ledger)
            for i, (chance, a, c) in before.items():
                ref = train[len(rows)]
                assert ref["ref"] == (run, n, i)
                ctx, mass, _ = ref["row"]
                torch.testing.assert_close(a.new_tensor(mass), torch.lerp(c, a, chance), rtol=0, atol=1e-10)
                if components is not None:
                    components.append((a, c))
                rows.append((ctx, mass, chance))
                labels.append(float(not swap))
    fresh = b.fresh.read(ROOT / "rtm-autoresearch-756-regime-evidence.json.gz")
    assert digest(fresh["sealed"]) == fresh["seal"]
    data = fresh["sealed"]["data"]
    correct, p = identity.reference(data, weights, components=components)
    for item, r in zip(data["tests"], p, strict=True):
        ctx, mass, _ = item["row"]
        rows.append((ctx, mass, float(r)))
    assert len(rows) == 512 and sum(labels) == sum(correct) == 128
    return rows, train, data["tests"], labels, correct, fresh


def patch_bridge(bridge):
    w = probe.reshape(bridge.projection[:, 16:32])
    columns = w.double()
    norm = (columns - columns.mean(1, keepdim=True)).norm()
    q = torch.linalg.qr(columns, mode="reduced")[0]
    v = torch.randn(len(w), dtype=torch.float64, generator=torch.Generator().manual_seed(76201))
    v = v - q @ (q.T @ v)
    v = v * (norm / 4 / v.norm())
    assert (columns.T @ v).abs().max() <= 1e-10 * norm**2
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(w)
        bridge.projection[:, 5].copy_(v)
        bridge.gate.weight[:, len(w) + 5] = 0
    return float(v.norm())


def panels():
    return [(c, m, 0.5) for c, m, _ in probe.calibration_rows()] + [
        (c, [1 / 16] * 16, v) for c in range(4) for v in (0.1, 0.9)
    ]


def run(runtime, bridge, rows, basis=None):
    values = []

    def capture(_module, inputs):
        state = inputs[0][:, -1].float()
        if basis is not None:
            state = state @ basis
        values.append(state.cpu())

    with runtime.model.get_output_embeddings().register_forward_pre_hook(capture):
        for i in range(0, len(rows), 16):
            part = rows[i : i + 16]
            batch, memory, _ = probe.cross.tensors(runtime, [(c, m, 0.5) for c, m, _ in part])
            assert torch.count_nonzero(memory[:, 5]) == 0
            memory[:, 5] = memory.new_tensor([r - 0.5 for _, _, r in part])
            runtime.odds(batch, bridge, memory)
    return torch.cat(values)


@torch.inference_mode()
def infer(args):
    rows = b.fresh.read(args.data)
    assert len(rows) == 512 and all(len(m) == 16 and abs(sum(m) - 1) < 1e-10 and 0 <= r <= 1 for _, m, r in rows)
    runtime, bridge = probe.hidden.load_runtime(args)
    length = patch_bridge(bridge)
    public = json.loads(args.public.read_bytes())["public"]
    before = list(probe.cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    panel = panels()
    states = run(runtime, bridge, panel).double()
    contexts = torch.tensor([x[0] for x in panel])
    for k in range(4):
        states[contexts == k] -= states[contexts == k].mean(0)
    _, s, vh = torch.linalg.svd(states, full_matrices=False)
    basis = vh[:16].T.float().contiguous().to(runtime.device)
    proof = {
        "input": digest(rows),
        "model": args.model,
        "bridge": probe.hidden.sha256_file(args.bridge),
        "panel": digest(panel),
        "singular": s.tolist(),
        "norm": length,
        "basis": basis.cpu().tolist(),
        "public": probe.hidden.sha256_file(args.public),
    }
    for key, samples in (("neutral", [(c, m, 0.5) for c, m, _ in rows]), ("trust", rows)):
        proof[key] = run(runtime, bridge, samples, basis).tolist()
    after = probe.cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    proof["ordinary"] = probe.cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    b.fresh.write(args.output, proof)
    print(args.model, len(rows))


def audit(files):
    rows, train, test, old_labels, truth, fresh = dataset()
    ctx = torch.tensor([c for c, _, _ in rows])
    train_y = torch.tensor(old_labels, dtype=torch.float64)
    outcomes = []
    targets = torch.tensor([s["targets"] for s in train], dtype=torch.float64)
    reply = torch.tensor([s["reply"] for s in test])
    for sample in test:
        j, i = sample["index"]
        run = regime.RUNS[j // 16]
        trial.select_fixture(run)
        scope = fresh["sealed"]["data"]["groups"][str(run)][j % 16]
        meta = scope["meta"]
        packet = fresh["outcomes"][meta["name"]][i]
        outcomes.append(trial.verified_outcome(meta, scope["rows"][i], packet, fresh["seal"], scope["split"]))
    outcomes = np.asarray(outcomes)
    novel = np.array([s["novel"] for s in test])
    references = {
        "sourceOdds": float(np.mean((truth - np.array([r for _, _, r in rows[256:]])) ** 2)),
        "direct": float(np.mean((outcomes - np.array([s["direct"] for s in test])) ** 2)),
    }
    reports = {}
    for file in files:
        proof = b.fresh.read(file)
        model = proof["model"]
        assert model in regime.MODELS and model not in reports
        assert proof["input"] == digest(rows) and proof["panel"] == digest(panels())
        assert proof["bridge"] == b.fresh.BRIDGES[674][model][1]
        assert proof["public"] == fresh["sealed"]["proofs"][model]["public"]
        ordinary = proof["ordinary"].values()
        preserved = sum(s["cases"] for s in ordinary) == 612 and all(s["maxLogitDelta"] == 0 for s in ordinary)
        losses = {}
        for arm in ("neutral", "trust"):
            x = torch.tensor(proof[arm], dtype=torch.float64)
            assert x.shape == (512, 16)
            correct = identity.ridge(x, ctx, train_y)
            # Only the first half supplies conditional training targets.
            task = delayed.decode(x, ctx, torch.cat([targets, torch.full_like(targets, torch.nan)]))
            y = task[torch.arange(256), reply].numpy()
            losses[arm] = {"source": (correct - truth) ** 2, "task": (y - outcomes) ** 2}
        gains = {k: delayed.compare(losses["neutral"][k] - losses["trust"][k], novel) for k in ("task", "source")}
        metrics = {k: {m: float(l.mean()) for m, l in item.items()} for k, item in losses.items()}
        passed = (
            preserved
            and metrics["trust"]["source"] <= 0.05
            and gains["source"]["gain"] >= 0.01
            and gains["task"]["gain"] >= -0.0005
        )
        reports[model] = {
            "brier": metrics,
            "gains": gains,
            "preserved": preserved,
            "advance": passed,
            "sha256": probe.hidden.sha256_file(file),
        }
    return {"run": 762, "train": 256, "test": 256, "references": references, "reports": reports}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare").add_argument("file", type=Path)
    model = sub.add_parser("infer")
    model.add_argument("--model", choices=regime.MODELS, required=True)
    model.add_argument("--device", default="cuda")
    for key in ("checkpoint", "bridge", "report", "data", "public", "output"):
        model.add_argument("--" + key, type=Path, required=True)
    sub.add_parser("audit").add_argument("files", nargs=2, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        b.fresh.write(args.file, dataset()[0])
    elif args.mode == "infer":
        infer(args)
    else:
        b.decoder.print_report(audit(args.files))


if __name__ == "__main__":
    main()
