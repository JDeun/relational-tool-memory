"""R1000/1001. Separate a numerical tie from a revealed verification response."""

import argparse

import numpy as np
import rtm_cause_recheck_gate as gate
import torch

b, trial, root, learn, engine = gate.b, gate.trial, gate.root, gate.learn, gate.engine
TOL = 1e-12
PRIOR = np.array([i < 0 for i, j in engine.train.NODES])


def path(model):
    assert model in engine.MODELS
    return root / f"rtm-autoresearch-1001-{model}-choices.json.gz"


def gap(x):
    prob = x.sum((-1, -2))
    return prob[..., 1] - prob[..., 2]


def chronological(x, prices, margins, s, mask):
    def query(ids):
        return np.where(mask.ravel()[ids], s.ravel()[ids], 0.0).tolist()

    pairs, trace = engine.train.sequential(margins, query)
    np.testing.assert_array_equal(pairs, learn.expand(x, prices, s * mask))
    ids = np.array([idx for idx, _ in trace], dtype=int)
    first = PRIOR[ids % len(PRIOR)]
    active = mask.ravel()[ids]
    return pairs, {
        "visited": len(ids),
        "applied": int(active.sum()),
        "before": int(first.sum()),
        "beforeApplied": int((first & active).sum()),
        "trace": trial.digest(trace),
    }


def decide(x, prices, margins, s, other):
    active = x[:, learn.ACTIVE]
    n = len(x)
    assert active.shape == (n, len(PRIOR), 3, 2, 2)
    g = gap(active)
    reverse = gap(active[..., ::-1, ::-1].copy())
    single = gap(active.astype(np.float32))
    assert g.shape == s.shape == other.shape
    before = np.broadcast_to(PRIOR, g.shape)
    after = ~before
    diag = {
        "before": int(before.sum()),
        "beforeMax": float(abs(g[before]).max()),
        "beforePos": int((g[before] > 0).sum()),
        "beforeNeg": int((g[before] < 0).sum()),
        "beforeZero": int((g[before] == 0).sum()),
        "afterTies": int((abs(g[after]) <= TOL).sum()),
        "after": int(after.sum()),
    }
    selected, reads = {}, {}
    for name, signal, mask in [
        ("strict", s, g > 0),
        ("reverse", s, reverse > 0),
        ("single", s, single > 0),
        ("afterChange", s, after & (g > TOL)),
        ("afterReverse", s, after & (reverse > TOL)),
        ("directAfter", other, after & (g > TOL)),
        ("afterFault", s, after & (g < -TOL)),
        ("afterAny", s, after),
        ("beforeOnly", s, before & (g > 0)),
    ]:
        selected[name], reads[name] = chronological(x, prices, margins, signal, mask)
    pair = np.array(learn.policy.PAIRS)
    base = pair[learn.expand(x, prices, np.zeros_like(s))]
    for name in (
        "afterChange",
        "afterReverse",
        "directAfter",
        "afterFault",
        "afterAny",
    ):
        assert reads[name]["beforeApplied"] == 0
        np.testing.assert_array_equal(pair[selected[name]][:, 0], base[:, 0])
    for name in ("reverse", "single", "afterReverse", "afterChange"):
        earlier = "afterChange" if name == "afterReverse" else "strict"
        changed = pair[selected[name]] != pair[selected[earlier]]
        diag[name] = {
            "pairs": int(changed.any(1).sum()),
            "first": int(changed[:, 0].sum()),
        }
    diag["robust"] = selected["afterChange"] == selected["afterReverse"]
    return selected, reads, diag


def prepare(model):
    data, x, prices, margins = engine.inputs()
    raw = root / f"rtm-autoresearch-922-{model}.json.gz"
    proof = b.fresh.read(raw)
    _, meta = engine.validate(proof, model, x, prices, margins)
    old = b.fresh.read(gate.path(model))
    assert meta["valid"] and old["raw"] == b.decoder.sha256_file(raw)
    m, d = learn.fit.tensors(data["held"]["x"], "cpu")
    archive = b.fresh.read(root / "rtm-autoresearch-922-choices.json.gz")
    w = torch.tensor(archive["training"]["bilinear"]["matrix"], dtype=torch.float32)
    other = (learn.model.bilinear(m, d, w).sigmoid() - 0.5).numpy().reshape(384, 27)
    np.testing.assert_array_equal(
        learn.expand(x, prices, other), archive["choices"]["bilinear"]
    )
    s = np.array(proof["predictions"]["residual"]).reshape(384, 27)
    choices, reads, stats = decide(x, prices, margins, s, other)
    assert choices["strict"] == old["choices"]["whenChange"]
    return {
        "run": 1001,
        "model": model,
        "source": trial.digest(old),
        "tolerance": TOL,
        "choices": choices,
        "reads": reads,
        "audit": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=engine.MODELS, required=True)
    model = parser.parse_args().model
    torch.set_num_threads(1)
    assert not path(model).exists()
    doc = prepare(model)
    b.fresh.write(path(model), doc)
    print(
        trial.digest(doc),
        doc["audit"],
        doc["reads"]["strict"],
        doc["reads"]["afterChange"],
    )
