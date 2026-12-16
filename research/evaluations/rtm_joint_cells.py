"""R766. Recover four joint cells before conditioning on a delayed response."""

from pathlib import Path

import numpy as np
import rtm_regime_trial as regime
import torch

from rtm_model.revision_evidence import digest

b, delayed = regime.b, regime.delayed
ROOT = Path("research/results")


def cells(raw):
    return raw.reshape(len(raw), 4, 4).sum(1)


def condition(joint, replies):
    likelihood = joint.new_tensor([[0.99, 0.99, 0.01, 0.01], [0.01, 0.01, 0.99, 0.99]])[replies]
    mass = joint.clamp_min(0)
    mass[mass.sum(1) == 0] = 0.25
    mass = mass / mass.sum(1, keepdim=True)
    after = mass * likelihood
    return after[:, 1::2].sum(1) / after.sum(1)


def recover(x, ctx, train_joint):
    split = len(train_joint)
    pred = x.new_full((len(x) - split, 4), torch.nan)
    for k in range(4):
        a, c = ctx[:split] == k, ctx[split:] == k
        for i in range(4):
            center, scale, coef, bias = delayed.probe.fit(x[:split][a], train_joint[a, i], "linear", 0.01)
            pred[c, i] = bias + ((x[split:][c] - center) / scale) @ coef
    assert torch.isfinite(pred).all()
    return pred


def inputs(train, fresh):
    archive = fresh["sealed"]
    tests = archive["data"]["tests"]
    ctx = torch.tensor([s["row"][0] for s in train + tests])
    signals = {"raw": torch.tensor([s["row"][1] for s in train + tests], dtype=torch.float64)}
    for name in delayed.probe.MODELS:
        ref = b.fresh.read(ROOT / f"rtm-autoresearch-751-{name}.json.gz")
        assert ref["input"] == digest([s["row"] for s in train])
        proofs = [ref]
        if name in regime.MODELS:
            new = archive["proofs"][name]
            assert new["calibration"] == ref["calibration"] and new["input"] == digest([s["row"] for s in tests])
            proofs.append(new)
        x = []
        for i, p in enumerate(proofs):
            contexts = ctx[:512] if i == 0 else ctx[512:]
            x.append(
                torch.tensor(p["aligned"], dtype=torch.float64)
                - torch.tensor(p["anchors"], dtype=torch.float64)[contexts, 16:]
            )
        signals[name + "/aligned"] = torch.cat(x)
    return ctx, signals


def study(decoder=recover):
    samples = delayed.examples()
    fresh = b.fresh.read(ROOT / "rtm-autoresearch-756-regime-evidence.json.gz")
    assert digest(fresh["sealed"]) == fresh["seal"]
    tests = fresh["sealed"]["data"]["tests"]
    ctx, xs = inputs(samples, fresh)
    paths = [ROOT / f"rtm-autoresearch-751-{name}.json.gz" for name in delayed.probe.MODELS]
    refs, _ = delayed.forecasts(samples, paths)
    observed = list(delayed.labels(samples[256:]))
    for case in tests:
        j, i = case["index"]
        run = regime.RUNS[j // 16]
        regime.trial.select_fixture(run)
        scope = fresh["sealed"]["data"]["groups"][str(run)][j % 16]
        meta = scope["meta"]
        packet = fresh["outcomes"][meta["name"]][i]
        observed.append(regime.trial.verified_outcome(meta, scope["rows"][i], packet, fresh["seal"], scope["split"]))
    joint = cells(xs["raw"])
    table = {}
    for run, n, pred in ((751, 256, refs), (756, 512, fresh["sealed"]["predictions"])):
        block = (samples + tests)[n : n + 256]
        reply = torch.tensor([c["reply"] for c in block])
        y = np.array(observed[n - 256 : n])
        novel = np.array([c["novel"] for c in block])
        direct = condition(joint[n : n + 256], reply).numpy()
        np.testing.assert_allclose(direct, np.asarray(pred["direct"]), rtol=0, atol=1e-10)
        scores = {}
        for name, x in xs.items():
            if len(x) < n + 256:
                continue
            old = np.asarray(pred[name])
            values = decoder(x[: n + 256], ctx[: n + 256], joint[:n])
            new = condition(values, reply).numpy()
            loss = [float(np.mean((y - z) ** 2)) for z in (old, new)]
            mse = [float(np.mean((z - direct) ** 2)) for z in (old, new)]
            scores[name] = {
                "brier": loss,
                "mse": mse,
                "rowsWithNegativeCells": int((values.min(1).values < 0).sum()),
                "pass": mse[1] <= mse[0] * 0.9 and loss[1] <= loss[0] + 0.0005,
                "vsDirect": delayed.compare((y - direct) ** 2 - (y - new) ** 2, novel),
            }
        table[str(run)] = scores
    selected = [name for name in regime.MODELS if all(block[name + "/aligned"]["pass"] for block in table.values())]
    return {
        "run": 766,
        "order": ["conditional", "fourCells"],
        "testPerSplit": 256,
        "reports": table,
        "selected": selected,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(study())
