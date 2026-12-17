"""R1789. Intervene only on the most recently corrected slot of a fixed history."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_slot_query_fit as trial
import torch

net, fit, reader = trial.net, trial.fit, trial.reader
data = trial.original.data
LOCK = "1034f79ac9c07d881f978a33f16f30894da0a6d9c3643f96c28436c85b98d02c"
PATH = reader.root / "rtm-autoresearch-1789-damage.npz"
TIMES = reader.root / "rtm-autoresearch-1789-times.json"


def interventions(rows, index, joint, positions):
    i, j = np.nonzero(index >= 2)
    k = positions[i, j, 0]
    assert (k >= 0).all() and (k < j).all()
    original = rows[:, (index >= 2).ravel()]
    clean, fault = [
        torch.from_numpy((joint[h, i, k] - joint[2, i, k]).reshape(-1, 8))
        for h in (0, 1)
    ]
    torch.testing.assert_close(
        original[:, :, 8:16], clean.expand(2, -1, -1), rtol=0, atol=0
    )
    damaged = original.clone()
    damaged[:, :, 8:16] = fault
    withdrawn = damaged.clone()
    withdrawn[:, :, 8:16] = 0
    repaired = damaged.clone()
    repaired[:, :, 8:16] = clean
    assert torch.equal(repaired, original)
    return original, damaged, withdrawn, repaired


def difference(z, mass, count):
    assert z.shape == (len(count), 8, 8) and count.min() >= 2 and count.max() <= 7
    active = torch.arange(7, device=z.device)[None, None, :] < count[:, None, None]
    m = mass[..., :7] * active
    weighted = m * (4 * z[..., :7].tanh()).exp()
    share = weighted[..., 0] / weighted.sum(-1)
    ref = m[..., 0] / m.sum(-1)
    return (share - ref).mean(-1)


def measure(model, source, variants, eligible, product):
    with np.load(source, allow_pickle=False) as f:
        w = torch.from_numpy(f["matrix"][fit.net.KINDS.index("internal")])
        ref = f["prob"][0][:, eligible]
        np.testing.assert_array_equal(model.base.mass.numpy(), f["mass"])

    def read(x):
        batches = x.reshape(-1, 73).split(128)
        v = torch.cat([net.forecast(model, b, w, "internal") for b in batches])
        return v[..., 1].sum(-1).reshape(2, -1).numpy()

    probs = []
    margins = []
    elapsed = []
    with torch.no_grad():
        for i, x in enumerate(variants):
            start = perf_counter()
            probs.append(read(x))
            elapsed.append(perf_counter() - start)
            print("product", product, "mode", i, elapsed[-1], flush=True)
            if i < 2:
                t = x.reshape(-1, 73)
                z = net.writes(t, w, "internal")
                if product:
                    z = trial.query.interact(z)
                margins.append(
                    difference(z, model.base.mass, t[:, 72].long())
                    .reshape(2, -1)
                    .numpy()
                )
    errors = [float(abs(probs[i] - ref).max()) for i in (0, 3)]
    assert max(errors) <= 1e-10
    np.testing.assert_array_equal(probs[3], probs[0])
    if not product:
        np.testing.assert_array_equal(np.array(margins)[:, 0], np.array(margins)[:, 1])
    return np.stack(probs[:3]), np.stack(margins), errors, elapsed


def prepare(path):
    assert (
        reader.sha(trial.PATH) == LOCK and reader.sha(trial.original.PATH) == trial.OLD
    )
    _, d, _, rows = data.inputs()
    pos, _ = data.collect(d[0], d[4])
    variants = interventions(rows, d[1], d[4], pos)
    eligible = d[1] >= 2
    p, delta, err, times = [], [], [], {}
    for key, cls, src in (
        ("plain", net.Reader, trial.original.PATH),
        ("product", trial.query.Reader, trial.PATH),
    ):
        model = cls(path)
        before = model.base.net.ordinary()
        v, m, e, t = measure(model, src, variants, eligible, key == "product")
        assert torch.equal(before, model.base.net.ordinary())
        p.append(v)
        delta.append(m)
        err.append(e)
        times[key] = t
        del model
    return {
        "prob": np.stack(p),
        "margin": np.stack(delta),
        "errors": np.array(err),
        "sources": np.array([trial.OLD, LOCK]),
        "eligible": eligible,
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1789)
