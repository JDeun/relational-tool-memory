"""R1926–27. Replay frozen delivery models and all possible single rechecks on fresh observations."""

import sys
from time import perf_counter

import numpy as np
import rtm_carry_delivery_panel as panel
import rtm_carry_delivery_review_data as data
import torch

run, study, tree = data.run, data.study, data.tree
sha = tree.sha
BASE = panel.PATH.with_name("rtm-autoresearch-1926-mixture.npz")
REVIEW = BASE.with_name("rtm-autoresearch-1927-review.npz")


def save(path, doc):
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(path.name, sha(path), flush=True)


def build(items):
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    h = panel.training_hazard()
    rows, steps, slots, originals = [], [], [], []
    assert tuple(item["version"] for item in items) == panel.fresh.VERSIONS
    for item in items:
        for j, _, args, _ in panel.histories(item, weights, h):
            checks = item["checks"][j]
            assert args[3] == [c["step"] for c in checks]
            selected = panel.train.select(args)
            assert selected == [c["branch"] for c in checks]
            value = tree.tree(args, selected)
            bits = int(np.array([c["bit"] for c in checks]) @ (2 ** np.arange(8)))
            tree.audit(args, selected, value, [bits, bits ^ 255, bits ^ 85])
            originals.append(bits)
            rows.append(value)
            steps.append(args[3])
            slots.append(selected)
        print(item["version"], len(rows), flush=True)
    steps = np.stack(steps)
    assert steps.shape == (256, 8) and (np.diff(steps, axis=1) > 0).all()
    offsets = np.cumsum([0] + [r.shape[1] for r in rows])
    values = np.concatenate(rows, axis=1)
    pred = run.integrate(values, steps, run.priors())
    np.testing.assert_allclose(pred[0], values[1], rtol=0, atol=1e-12)
    for j, seq in enumerate(steps):
        index = run.indices(seq, offsets[j], originals[j])
        assert np.ptp(pred[1, index], axis=0).max() < 1e-12
    base = {
        "steps": steps,
        "slots": np.stack(slots),
        "original": np.array(originals),
        "offsets": offsets,
        "priors": run.priors(),
        "names": np.array(run.NAMES),
        "predictions": pred,
    }
    return base, values


def review(base, values):
    steps = base["steps"]
    p, z, loc = study.condition(values, steps, base["predictions"][-1])
    decision, impact = study.decide(z, p[:, :, loc])
    assert decision.shape == (7, 256, 16) and 0 < z.min() <= z.max() < 1
    x = data.features(values, steps, base["offsets"], z, p, loc)
    np.testing.assert_allclose(
        x[..., 1, 6], impact.transpose(1, 2, 0), rtol=0, atol=1e-14
    )
    doc = {
        "rules": np.array(study.RULES),
        "predictions": p,
        "choice": decision,
        "posterior": z,
        "impact": impact,
        "location": loc,
        "x": x,
    }
    for j in range(len(steps)):
        data.review.actions(doc, base, j)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert sha(panel.PATH) == sys.argv[1]
    start = perf_counter()
    base, values = build(panel.b.fresh.read(panel.PATH)["entries"])
    base["source"] = np.array(sys.argv[1])
    save(BASE, base)
    print("base seconds including audit", perf_counter() - start, flush=True)
    start = perf_counter()
    doc = review(base, values)
    doc["source"] = np.array(sha(BASE))
    save(REVIEW, doc)
    print("review seconds including audit", perf_counter() - start)
