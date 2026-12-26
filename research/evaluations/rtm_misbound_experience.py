"""R745. Assess the provenance of a retrieved experience, conditional on logged actions."""

from pathlib import Path

import numpy as np
import rtm_reliability_trial as rel
import torch

from rtm_model.revision_evidence import digest

b = rel.b
trial = rel.trial
FIXED = rel.learn.FIXED


def replay(first, prior, rows, ledger, trust=0.90):
    # Recompute with a single prior too. Linear unnormalized filtering commutes
    # with mixing initial distributions, but normalized forecasts do not.
    filters = [FIXED(start, prior) for start in (first, prior, torch.lerp(prior, first, trust))]
    belief = first.new_tensor([trust, 1 - trust])
    result = []
    for i, (obs, base, point, reported) in enumerate(rows):
        mass = []
        for state in filters:
            state.observe(obs, base)
            mass.append(state.finish(point, reported, ledger.get(i))[0])
        belief *= torch.stack([s.normalizer for s in filters[:2]])
        belief /= belief.sum()
        posterior = belief @ torch.stack(mass[:2])
        torch.testing.assert_close(mass[2], posterior, atol=1e-10, rtol=0)
        old, ignore, adaptive = [x[1::2].sum() for x in mass]
        result.append(torch.stack([old, ignore, adaptive, torch.lerp(ignore, old, trust), belief[0]]))
    return torch.stack(result)


def inputs(weights, archive):
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    data = sealed["data"]
    for r, run in enumerate(b.NOISY):
        trial.select_fixture(run)
        scopes = data["groups"][str(run)]
        for j, scope in enumerate(scopes):
            start = r * 1024 + j * 64
            cases = data["cases"][start : start + 64]
            source, (first, prior, rows), _ = rel.checks.causes.primary(weights, scope)
            other = scopes[(j // 8) * 8 + (j + 1) % 8]
            assert other["split"] == scope["split"] and other["group"] == (scope["group"] + 1) % 8
            history = trial.calibration_masks(other["meta"], other["events"], other["split"], other["group"])
            swapped = weights.posterior(history)[0]
            ledger = {i: rel.checks.read(source, i, "degraded") for i, c in enumerate(cases) if c["selected"]}
            assert len(ledger) == 8
            meta = scope["meta"]
            packets = archive["outcomes"][meta["name"]]
            labels = [
                trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"])
                for row, packet in zip(scope["rows"], packets, strict=True)
            ]
            yield (first, swapped, prior, rows, ledger), cases, labels


def evaluate(weights, archive):
    traces = []
    answers = []
    novel = []
    for (first, other, prior, rows, ledger), cases, labels in inputs(weights, archive):
        original = replay(first, prior, rows, ledger)
        shifted = replay(other, prior, rows, ledger)
        torch.testing.assert_close(
            original[:, 0], first.new_tensor([c["direct"]["gain"] for c in cases]), atol=1e-12, rtol=0
        )
        assert torch.equal(shifted[:, 1], original[:, 1])
        traces.append(torch.stack([original, shifted]))
        answers.extend(labels)
        novel.extend(c["novel"] for c in cases)
    assert len(traces) == 32
    table = {}
    for name, values in zip(("original", "swapped"), torch.stack(traces, 1).numpy(), strict=True):
        prob = values[:, :, 4]
        loss = (values[:, :, :4].reshape(-1, 4) - np.array(answers)[:, None]) ** 2
        methods = ("given", "ignore", "update", "fixed")
        table[name] = {
            "trustFirstEight": float(prob[:, :8].mean()),
            "trustLastEight": float(prob[:, -8:].mean()),
            "lastPerScope": prob[:, -1].tolist(),
            "brier": dict(zip(methods, loss.mean(0).tolist(), strict=True)),
            "improvement": {
                k: b.pooled(loss[:, i] - loss[:, 2], np.array(novel)) for i, k in enumerate(methods) if k != "update"
            },
        }
    clean = table["original"]["improvement"]["given"]
    shifted = table["swapped"]["improvement"]["given"]
    passed = shifted["pass"] and min(shifted["perRun"]) >= 0 and min(clean["perRun"]) >= -0.0005
    return {"run": 745, "seal": archive["seal"], "cases": len(answers), "conditions": table, "advance": passed}


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-741-budget-evidence.json.gz"))
    b.decoder.print_report(evaluate(b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS), archive))
