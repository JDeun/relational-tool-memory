"""R1168. Verify backbone writes and freeze assignment choices before scoring."""

import argparse

import numpy as np
import rtm_link_direct as study
import torch

test = study.test


def raw(m):
    return test.root / f"rtm-autoresearch-1168-{m}.json.gz"


def archive(m):
    return test.root / f"rtm-autoresearch-1168-{m}-choices.json.gz"


def verify(m, doc, proof):
    assert (
        proof["run"] == 1168
        and proof["model"] == m
        and proof["inputs"] == study.fit.DIGEST
    )
    assert (
        proof["report"]
        == test.b.fresh.read(test.root / f"rtm-autoresearch-903-{m}.json.gz")["report"]
    )
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all() and np.linalg.norm(w) > 0
    assert len(proof["trainingLoss"]) == 32 and np.isfinite(proof["trainingLoss"]).all()
    ordinary = proof["ordinary"]
    assert sum(v["cases"] for v in ordinary.values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary.values()
    )
    pred = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert all(
        s.shape == (320,) and np.isfinite(s).all() and abs(s).max() <= 1
        for s in pred.values()
    )
    assert all(pred[k].min() >= 0 for k in ("prior", "withdrawn", "learned", "frozen"))
    np.testing.assert_allclose(
        pred["learned"] - pred["frozen"], pred["residual"], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        pred["withdrawn"] - pred["prior"], pred["retracted"], rtol=0, atol=1e-7
    )
    log = np.asarray(doc["train"]["log"] + doc["held"]["log"])
    checks = {"trainingReference": proof["trainingRefDrift"]}
    for k in ("removed", "currentOnly", "retracted", "restored"):
        ref = pred["residual"] if k == "restored" else np.zeros(320)
        checks[k] = float(abs(pred[k] - ref).max())
        np.testing.assert_array_equal(log + 16 * pred[k] > 0, log + 16 * ref > 0)
    assert all(0 <= v <= 1e-6 for v in checks.values())
    return (log + 16 * pred["residual"] > 0).astype(int), checks


def prepare(m):
    doc = study.source()
    proof = test.b.fresh.read(raw(m))
    flags, checks = verify(m, doc, proof)
    train = doc["train"]
    cost = study.fit.Assignment(train["category"], train["twin"], "cpu")
    base = study.swap.inputs()[0]
    history = test.b.fresh.read(study.swap.audit.study.archive(None))
    assert test.digest(history) == study.swap.audit.stream.DIRECT
    outputs = study.decode(flags[:128], flags[128:], {}, cost, base, history)
    return {
        "run": 1168,
        "model": m,
        "sha256": test.b.decoder.sha256_file(raw(m)),
        "checks": checks,
        "row": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    model = parser.parse_args().model
    path = archive(model)
    assert not path.exists()
    doc = prepare(model)
    test.b.fresh.write(path, doc)
    print(model, test.digest(doc))
