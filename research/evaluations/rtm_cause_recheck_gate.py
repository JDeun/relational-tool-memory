"""R998. Use a frozen internal correction only on branches supporting a rule change."""

import argparse
import json

import numpy as np
import rtm_recheck_internal as engine
import torch

b, trial, root, learn = engine.b, engine.trial, engine.ROOT, engine.learn


def path(model):
    assert model in engine.MODELS
    return root / f"rtm-autoresearch-998-{model}-choices.json.gz"


def choose(x, prices, margins, scores, other):
    active = x[:, learn.ACTIVE]
    prob = active.sum((-1, -2))
    c, f = prob[..., 1], prob[..., 2]
    assert scores.shape == c.shape == f.shape == other.shape
    choices, reads = {}, {}
    for name, signal, gate in [
        ("whenChange", scores, c > f),
        ("whenFault", scores, f > c),
        ("always", scores, np.ones_like(c)),
        ("never", scores, np.zeros_like(c)),
        ("scaled", scores, c),
        ("directChange", other, c > f),
    ]:

        def query(ids, s=signal, g=gate):
            return (s.ravel()[ids] * g.ravel()[ids]).tolist()

        pairs, trace = engine.train.sequential(margins, query)
        np.testing.assert_array_equal(pairs, learn.expand(x, prices, signal * gate))
        choices[name] = pairs
        reads[name] = {
            "visited": len(trace),
            "applied": int(sum(gate.ravel()[i] != 0 for i, _ in trace)),
            "trace": trial.digest(trace),
        }
    return choices, reads


def prepare(model):
    data, x, prices, margins = engine.inputs()
    raw = root / f"rtm-autoresearch-922-{model}.json.gz"
    proof = b.fresh.read(raw)
    pairs, meta = engine.validate(proof, model, x, prices, margins)
    assert meta["valid"]
    ref = b.fresh.read(learn.LOCK)
    controls = b.fresh.read(root / "rtm-autoresearch-922-choices.json.gz")
    direct, train = learn.direct(data, x, prices)
    assert controls["training"] == train and controls["choices"] == {
        k: v.tolist() for k, v in direct.items()
    }
    m, d = learn.fit.tensors(data["held"]["x"], "cpu")
    w = torch.tensor(train["bilinear"]["matrix"], dtype=torch.float32)
    other = (learn.model.bilinear(m, d, w).sigmoid() - 0.5).numpy().reshape(384, 27)
    np.testing.assert_array_equal(learn.expand(x, prices, other), direct["bilinear"])
    scores = np.array(proof["predictions"]["residual"]).reshape(384, 27)
    choices, reads = choose(x, prices, margins, scores, other)
    assert choices["never"] == ref["choice"]["value"]
    np.testing.assert_array_equal(choices["always"], pairs)
    return {
        "run": 998,
        "model": model,
        "inputs": engine.train.DIGEST,
        "raw": b.decoder.sha256_file(raw),
        "choices": choices,
        "reads": reads,
    }


def report(model):
    doc = b.fresh.read(path(model))
    assert doc == prepare(model)
    score = learn.score
    rows, controls, key = score.replay(learn.PATHS, learn.LOCK)
    assert (
        key
        == json.loads((root / "rtm-autoresearch-921-budget.json").read_bytes())[
            "choices"
        ]
    )
    old = b.fresh.read(root / "rtm-autoresearch-922-choices.json.gz")
    controls.update(
        {k: np.asarray(v) for k, v in (old["choices"] | doc["choices"]).items()}
    )
    errors, _, t, novel, phase = score.results(rows, controls)
    ref = json.loads((root / f"rtm-autoresearch-922-{model}.json").read_bytes())
    assert doc["raw"] == ref["sha256"] and ref["valid"]
    results = {}
    for name in doc["choices"]:
        row = score.compare(errors, name, "value", novel, t, phase)
        for i, k in enumerate(score.PANELS):
            current = row["panels"][k]
            if name == "always":
                assert abs(current["gain"] - ref["panels"][str(k)]["gain"]) < 1e-12
            margins = {
                n: float((v[i] - errors[name][i]).mean())
                for n, v in errors.items()
                if n not in ("none", "all", name)
            }
            current.update(
                margins=margins,
                changes=int(
                    (controls[name] != controls["value"]).reshape(3, 128)[i].sum()
                ),
            )
            current["pass"] = (
                current["pass"]
                and min(margins.values()) >= 0.0005
                and current["novel"] >= 0
            )
        by = row["phases"]
        row["pass"] = (
            all(v["pass"] for v in row["panels"].values())
            and by["changedRule"] >= 0.001
            and min(
                by[k] for k in ("inspectionFault", "returnedRule", "returnedInspection")
            )
            >= -0.0005
        )
        results[name] = row
    return {
        "run": 998,
        "model": model,
        "heldTargets": 24576,
        "newTargets": 0,
        "decisions": trial.digest(doc),
        "results": results,
        "pass": results["whenChange"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=engine.MODELS, required=True)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        output = path(args.model)
        assert not output.exists()
        doc = prepare(args.model)
        b.fresh.write(output, doc)
        print(trial.digest(doc), doc["reads"])
    else:
        b.decoder.print_report(report(args.model))
