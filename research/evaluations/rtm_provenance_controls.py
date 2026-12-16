"""R763. Same provenance data for hidden, linear and analytic forecasts."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_provenance_input as provenance
import torch
from qwen_bridge import QwenBridge, joint_hypothesis_vectors

from rtm_model.revision_evidence import digest

probe, delayed = provenance.probe, provenance.delayed


@torch.no_grad()
def checks():
    rng = torch.Generator().manual_seed(76301)
    bridge = QwenBridge(hidden_size=128)
    for parameter in bridge.parameters():
        parameter.normal_(0, 0.03, generator=rng)
    base = deepcopy(bridge)
    base.projection[:, 16:32].copy_(probe.reshape(bridge.projection[:, 16:32]))
    length = provenance.patch_bridge(bridge)
    memory = joint_hypothesis_vectors(torch.randn(32, 16, generator=rng).softmax(1), torch.arange(32) % 2)
    assert torch.count_nonzero(memory[:, 5]) == 0
    hidden = torch.randn(32, 128, generator=rng)
    active = memory.clone()
    active[:, 5] = torch.linspace(-0.5, 0.5, len(memory))

    def gate(signal):
        return bridge.gate(torch.cat([hidden, signal], 1)).sigmoid()

    assert torch.equal(gate(active), gate(memory))
    neutral = bridge(hidden, memory)
    assert torch.equal(neutral, base(hidden, memory))
    assert torch.equal(base.projection[:, 16:32], bridge.projection[:, 16:32])
    injected = bridge(hidden, active)
    change = injected - neutral
    expected = gate(memory) * active[:, 5:6] * bridge.projection[:, 5]
    torch.testing.assert_close(change, expected, atol=1e-7, rtol=1e-5)
    assert torch.equal(bridge(hidden, memory), neutral)
    assert torch.equal(bridge(hidden, active), injected)
    assert abs(float(bridge.projection[:, 5].norm()) - length) < 1e-6
    return {
        "fixtureWidth": 128,
        "samples": 32,
        "restored": True,
        "gateIdentical": True,
        "maxDeviation": float((change - expected).abs().max()),
    }


def audit(files):
    rows, train, test, labels, source_y, fresh = provenance.dataset()
    ctx = torch.tensor([c for c, _, _ in rows])
    raw = torch.tensor([m for _, m, _ in rows], dtype=torch.float64)
    r = torch.tensor([p for _, _, p in rows], dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    target = torch.tensor([s["targets"] for s in train], dtype=torch.float64)
    take = torch.arange(256), torch.tensor([s["reply"] for s in test])
    novel = np.array([s["novel"] for s in test])
    actual = []
    for t in test:
        j, i = t["index"]
        run = provenance.regime.RUNS[j // 16]
        provenance.trial.select_fixture(run)
        scope = fresh["sealed"]["data"]["groups"][str(run)][j % 16]
        meta = scope["meta"]
        packet = fresh["outcomes"][meta["name"]][i]
        actual.append(provenance.trial.verified_outcome(meta, scope["rows"][i], packet, fresh["seal"], scope["split"]))
    actual = np.array(actual)

    def losses(x):
        source = provenance.identity.ridge(x, ctx, y)
        task = delayed.decode(x, ctx, torch.cat([target, torch.full_like(target, torch.nan)]))[take].numpy()
        return {"source": (source - source_y) ** 2, "task": (task - actual) ** 2}

    arms = {
        "linear": losses(torch.cat([raw, r[:, None] - 0.5], 1)),
        "neutral": losses(torch.cat([raw, torch.zeros_like(r[:, None])], 1)),
        "direct": {
            "source": (r[256:].numpy() - source_y) ** 2,
            "task": (np.array([s["direct"] for s in test]) - actual) ** 2,
        },
    }
    reports = {}
    for file in files:
        p = provenance.b.fresh.read(file)
        assert digest(rows) == p["input"]
        model = p["model"]
        assert model in provenance.regime.MODELS and model not in reports
        assert p["bridge"] == provenance.b.fresh.BRIDGES[674][model][1]
        x = torch.tensor(p["trust"], dtype=torch.float64)
        neutral = torch.tensor(p["neutral"], dtype=torch.float64)
        delta = (x - neutral).norm(dim=1)
        arms[model] = losses(x)
        comps = {
            f"{key}/{kind}": delayed.compare(arms[key][kind] - arms[model][kind], novel)
            for key in ("linear", "direct")
            for kind in ("task", "source")
        }
        reports[model] = {
            "comparisons": comps,
            "advance": all(c["pass"] for c in comps.values()),
            "changedStates": int((delta > 0).sum()),
            "meanStateDistance": float(delta.mean()),
            "maxStateDistance": float(delta.max()),
        }
    return {
        "run": 763,
        "train": 256,
        "test": 256,
        "invariants": checks(),
        "brier": {k: {a: float(l.mean()) for a, l in v.items()} for k, v in arms.items()},
        "reports": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs=2)
    torch.set_num_threads(1)
    provenance.b.decoder.print_report(audit(parser.parse_args().files))
