"""R1002. Decide whether a verification could distinguish change from inspector error."""

import argparse
import json

import numpy as np
import rtm_recheck_evidence as base
import torch

b, trial, root, learn, engine = base.b, base.trial, base.root, base.learn, base.engine
TOL = base.TOL
PRIMARY = "informative"
DIAGNOSTIC = {"afterReverse", "single", "reverse", "strict", "infoReverse"}


def path(model):
    assert model in engine.MODELS
    return root / f"rtm-autoresearch-1002-{model}-choices.json.gz"


def information(x):
    joint = x.sum(-1)
    p = joint.sum(-2)
    z = joint[..., 1, :] - joint[..., 2, :]
    mu = z.sum(-1, keepdims=True)
    posterior = np.divide(z, p, out=np.zeros_like(z), where=p > 0)
    j = (p * (posterior - mu) ** 2).sum(-1)
    variance = joint[..., 1:, :].sum((-1, -2)) - mu[..., 0] ** 2
    assert np.all((j >= 0) & (j <= variance + TOL))
    return j


def opportunity():
    train = learn.policy.load(learn.PATHS)[2][:128]
    return learn.policy.opportunity(information(train[:, learn.policy.EMPTY]))


def ranked(margin, signal, mask):
    def query(ids):
        return np.where(mask.ravel()[ids], signal.ravel()[ids], 0.0).tolist()

    pairs, trace = engine.train.sequential(margin.tolist(), query)
    full = np.full((len(margin), 36), np.nan)
    full[:, learn.ACTIVE] = margin + np.where(mask, signal, 0.0)
    np.testing.assert_array_equal(pairs, learn.policy.rank(full))
    indices = np.array([idx for idx, _ in trace], int)
    on = mask.ravel()[indices]
    before = base.PRIOR[indices % len(base.PRIOR)]
    return pairs, {
        "visited": len(trace),
        "before": int(before.sum()),
        "applied": int(on.sum()),
        "beforeApplied": int((on & before).sum()),
        "trace": trial.digest(trace),
    }


def plan(x, margins, s, other, price, reference):
    active = x[:, learn.ACTIVE]
    rev = active[..., ::-1, ::-1].copy()
    cost = np.array([price[j, 2 if i < 0 else 1] for i, j in engine.train.NODES])
    before = base.PRIOR[None, :]
    after = (~before) & (base.gap(active) > TOL)
    j = information(active) - cost
    hi = before & (j > TOL)
    lo = before & (j < -TOL)
    reversed_mask = (before & (information(rev) - cost > TOL)) | (
        (~before) & (base.gap(rev) > TOL)
    )
    m = np.array(margins)
    assert m.shape == j.shape == s.shape == other.shape
    choices, reads, changes = {}, {}, {}
    pairs = np.array(learn.policy.PAIRS)
    for name, margin, signal, mask in [
        (PRIMARY, m, s, hi | after),
        ("infoReverse", m, s, reversed_mask),
        ("directInfo", m, other, hi | after),
        ("lowInfo", m, s, lo | after),
        ("infoOnly", j, s, np.zeros_like(hi)),
        ("infoFirst", np.where(before, j, m), s, after),
    ]:
        choices[name], reads[name] = ranked(margin, signal, mask)
        diff = pairs[choices[name]] != pairs[reference]
        changes[name] = {
            "first": int(diff[:, 0].sum()),
            "second": int(diff[:, 1].sum()),
            "secondOnly": int((~diff[:, 0] & diff[:, 1]).sum()),
        }
    np.testing.assert_array_equal(
        pairs[choices["infoOnly"]][:, 0], pairs[choices["infoFirst"]][:, 0]
    )
    return {
        "choices": choices,
        "reads": reads,
        "changes": changes,
        "robust": choices[PRIMARY] == choices["infoReverse"],
        "eligible": int(hi.sum()),
        "ties": int((before & (abs(j) <= TOL)).sum()),
    }


def prepare(model):
    old = b.fresh.read(base.path(model))
    assert old == base.prepare(model)
    data, x, prices, margins = engine.inputs()
    proof = b.fresh.read(root / f"rtm-autoresearch-922-{model}.json.gz")
    s = np.array(proof["predictions"]["residual"]).reshape(384, 27)
    archive = b.fresh.read(root / "rtm-autoresearch-922-choices.json.gz")
    m, d = learn.fit.tensors(data["held"]["x"], "cpu")
    w = torch.tensor(archive["training"]["bilinear"]["matrix"], dtype=torch.float32)
    other = (learn.model.bilinear(m, d, w).sigmoid() - 0.5).numpy().reshape(s.shape)
    np.testing.assert_array_equal(
        learn.expand(x, prices, other), archive["choices"]["bilinear"]
    )
    price = opportunity()
    return dict(
        run=1002,
        model=model,
        source=trial.digest(old),
        prices=price.tolist(),
        **plan(x, margins, s, other, price, old["choices"]["afterChange"]),
    )


def passes(by):
    return (
        by["changedRule"] >= 0.001
        and min(
            by[k] for k in ("inspectionFault", "returnedRule", "returnedInspection")
        )
        >= -0.0005
    )


def report(model):
    doc = b.fresh.read(path(model))
    assert doc == prepare(model)
    source = json.loads((root / f"rtm-autoresearch-1001-{model}.json").read_bytes())
    assert doc["source"] == source["decisions"]
    score = learn.score
    rows, controls, key = score.replay(learn.PATHS, learn.LOCK)
    assert (
        key
        == json.loads((root / "rtm-autoresearch-921-budget.json").read_bytes())[
            "choices"
        ]
    )
    for p in (
        root / "rtm-autoresearch-922-choices.json.gz",
        base.gate.path(model),
        base.path(model),
        path(model),
    ):
        controls.update(
            {
                k: np.asarray(v)
                for k, v in b.fresh.read(p)["choices"].items()
                if k not in DIAGNOSTIC
            }
        )
    errors, _, t, novel, phase = score.results(rows, controls)
    results = {}
    for name in doc["choices"]:
        if name in DIAGNOSTIC:
            continue
        row = score.compare(errors, name, "value", novel, t, phase)
        for i, k in enumerate(score.PANELS):
            item = row["panels"][k]
            gains = {
                n: float((err[i] - errors[name][i]).mean())
                for n, err in errors.items()
                if n not in ("none", "all", name)
            }
            best = min(gains, key=gains.get)
            item.update(
                best=best,
                vsBest=gains[best],
                vsAfter=gains["afterChange"],
                margins=gains,
            )
            item["pass"] = item["pass"] and gains[best] >= 0.0005 and item["novel"] >= 0
        row["pass"] = all(v["pass"] for v in row["panels"].values()) and passes(
            row["phases"]
        )
        results[name] = row
    return {
        "run": 1002,
        "model": model,
        "decisions": trial.digest(doc),
        "heldTargets": 24576,
        "newTargets": 0,
        "changes": doc["changes"],
        "robust": doc["robust"],
        "results": results,
        "pass": doc["robust"] and results[PRIMARY]["pass"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=engine.MODELS, required=True)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.lock:
        assert not path(args.model).exists()
        doc = prepare(args.model)
        b.fresh.write(path(args.model), doc)
        print(
            trial.digest(doc),
            doc["reads"][PRIMARY],
            doc["changes"][PRIMARY],
            doc["robust"],
            doc["eligible"],
            doc["ties"],
        )
    else:
        b.decoder.print_report(report(args.model))
