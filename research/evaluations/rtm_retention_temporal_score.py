"""R972. Score cause identification separately from tool forecasts."""

import numpy as np
import rtm_retention_temporal as model
import torch

prior, trial, b = model.prior, model.trial, model.b
score = prior.score
DIGEST = "2298445cd1f18b179a1eca6d1d8928824f519ee65cf00e3254decac5caaacb07"


def report():
    doc = b.fresh.read(model.path)
    assert trial.trial.digest(doc) == DIGEST
    key, (pair, phase, y, ref) = prior.load_data()
    assert doc["evaluation"] == key and doc["inputs"] == prior.DIGEST
    base = np.concatenate([pair[1].sum(-1), ref[..., 1:2, :].swapaxes(-1, -2)], axis=-1)
    predictions = {"apply": base}
    train = doc["training"]
    for name, history in (("current", False), ("history", True)):
        record = doc["outputs"][name]
        w, retrain = model.fit(
            torch.tensor(train["mass"], dtype=torch.float64),
            torch.tensor(train["labels"]),
            history,
        )
        assert record["excluded"] == retrain["excluded"]
        np.testing.assert_allclose(w.numpy(), record["matrix"], atol=1e-10, rtol=0)
        a = (
            np.asarray(record["predictions"])
            .reshape(2, 2, 4, 8, 64, 4)
            .transpose(0, 2, 3, 1, 4, 5)
        )
        expected = model.predict(torch.from_numpy(pair[1]), w, history).numpy()
        np.testing.assert_allclose(a, expected, atol=1e-10, rtol=0)
        predictions[name] = a
    labels = np.eye(3)[np.where(phase < 3, phase, 0)]
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    results = {}
    for kind in ("cause", "target"):
        loss = {
            k: ((x[..., :3] - labels) ** 2).sum(-1)
            if kind == "cause"
            else (x[..., 3] - y) ** 2
            for k, x in predictions.items()
        }
        results[kind] = {
            k: score.contrasts(loss[k] - loss["history"], phase, indices)
            for k in ("apply", "current")
        }
        results[kind]["brier"] = {k: float(v.mean()) for k, v in loss.items()}
    main = results["target"]
    passed = all(
        score.uniform(main[k]["all"]) and main[k]["all"]["gain"] >= 0.0005
        for k in ("apply", "current")
    )
    passed = (
        passed
        and main["apply"]["rule"]["bounds"][0] > 0
        and all(
            main["apply"][k]["gain"] >= 0
            for k in ("fault", "ruleReturn", "faultReturn")
        )
    )
    return {
        "run": 972,
        "newTargets": 0,
        "commitment": key,
        "pass": passed,
        "inputs": DIGEST,
        "excluded": doc["outputs"]["history"]["excluded"],
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
