"""R991. Prospective outcome forecasts under two previously committed recheck budgets."""

import numpy as np
import rtm_aligned_evidence as replay
import rtm_exchange_score as score
import rtm_forecast_audit as audit
import torch

b, trial, root = replay.b, replay.trial, replay.root
joint = score.joint
PATH = root / "rtm-autoresearch-991-forecasts.json.gz"


def ids(entry):
    data = entry["data"]
    values = [
        r["query"]["attempt"]
        for scopes in data["groups"].values()
        for s in scopes
        for r in s["rows"]
    ]
    assert len(set(values)) == len(values) == 2048
    return values


def check_ids(doc):
    original = replay.original()
    train, held = [], []
    for i, _, entry, _ in replay.entries(0, 16):
        (train if i < 4 else held).extend(ids(entry))
    new = [key for v in audit.versions for key in ids(doc["entries"][str(v)])]
    assert trial.digest(sorted(train)) == original["trainIDs"]
    assert trial.digest(sorted(held)) == original["heldIDs"]
    assert trial.digest(sorted(new)) == doc["attemptDigest"]
    assert len(set(train + held + new)) == 40960


def inputs(doc):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    groups = {"eight": [], "two": []}
    for i, v in enumerate(audit.versions):
        entry = doc["entries"][str(v)]
        with audit.transfer.active(v):
            batch = replay.states.initial_states(
                weights, entry, i + 4, entry["matched"], 2
            )
            for j, ((initial, rows, ledger), cell) in enumerate(
                zip(batch, entry["cells"], strict=True)
            ):
                pair = doc["controls"]["value"][i * 32 + j]
                steps = cell["steps"]
                assert steps == sorted(ledger) and len(ledger) == 8
                selected = {
                    steps[k]: ledger[steps[k]] for k in replay.states.budget.PAIRS[pair]
                }
                for name, visible, ref in [
                    ("eight", ledger, cell["all"]),
                    ("two", selected, cell["p"][pair]),
                ]:
                    before, x = replay.replay(initial, rows, visible)
                    np.testing.assert_allclose(
                        x[..., 1].sum(-1), ref, rtol=0, atol=1e-10
                    )
                    groups[name].append((before, x))
    return {
        name: tuple(map(np.stack, zip(*rows, strict=True)))
        for name, rows in groups.items()
    }


def predict(arrays, earlier, conditional, combined):
    before, x = arrays
    a, c = joint.update.fit.inputs(
        [{"before": before.tolist(), "x": x.tolist()}], "cpu"
    )
    exact = torch.as_tensor(x, dtype=torch.double).reshape(-1, 3, 2)
    preds = {"removed": x[..., 1].sum(-1)}
    for name in ("linear", "bilinear"):
        w = torch.tensor(earlier["training"][name]["matrix"], dtype=torch.float32)
        fn = getattr(joint.base, name)
        _, s = joint.update.fit.predict(fn, a, c, w)
        preds[name] = replay.direct.forecast(x, s.numpy().reshape(x.shape[:-1]))
    for name, item in conditional["training"].items():
        fn = joint.base.linear if name == "outcomeLinear" else joint.base.bilinear
        w = torch.tensor(item["matrix"], dtype=torch.float32)
        _, s = joint.update.odds.predict(fn, a, c, w, name == "outcomeShared")
        preds[name] = joint.update.odds.forecast(exact, s).numpy().reshape(128, 64)
    for name, item in combined["training"].items():
        fn = joint.base.linear if name == "jointLinear" else joint.base.bilinear
        w = torch.tensor(item["matrix"], dtype=torch.float32)
        e, o = joint.update.read(fn, a, c, w)
        mode = {"evenOnly": "cause", "oddOnly": "outcome"}.get(name, "both")
        preds[name] = joint.update.forecast(exact, e, o, mode).numpy().reshape(128, 64)
    assert len(preds) == 10
    for p in preds.values():
        assert p.shape == (128, 64) and 0 <= p.min() <= p.max() <= 1
        np.testing.assert_allclose(p[:, 0], preds["removed"][:, 0], atol=1e-12, rtol=0)
    return {k: v.tolist() for k, v in preds.items()}


def build():
    doc, _ = audit.inputs.read()
    assert trial.digest(doc) == audit.observations
    check_ids(doc)
    earlier = b.fresh.read(joint.odds.aligned.controls.path)
    conditional = b.fresh.read(joint.odds.PATH)
    combined = b.fresh.read(joint.PATH)
    assert trial.digest(earlier) == joint.odds.aligned.PRED
    assert trial.digest(conditional) == joint.ref.DIGEST
    assert trial.digest(combined) == score.DIGEST
    groups = inputs(doc)
    return {
        "run": 991,
        "attempts": doc["attemptDigest"],
        "observations": audit.observations,
        "training": [joint.odds.aligned.PRED, joint.ref.DIGEST, score.DIGEST],
        "predictions": {
            name: predict(arrays, earlier, conditional, combined)
            for name, arrays in groups.items()
        },
    }


def vacant():
    assert not PATH.exists()
    for v in audit.versions:
        assert (
            not audit.target(v).exists()
            and not audit.target(v).with_suffix(".started").exists()
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    vacant()
    value = build()
    vacant()
    b.fresh.write(PATH, value)
    print(trial.digest(value), value["attempts"])
