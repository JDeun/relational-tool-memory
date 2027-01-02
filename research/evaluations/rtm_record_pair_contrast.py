"""R1009. Emphasize within-pair differences in training. Each test row is read alone."""

import argparse

import numpy as np
import rtm_record_pair_gap as gap
import torch

score = gap.score
direct, b, digest = score.direct, score.b, score.digest
fit = direct.fit
PATH = direct.root / "rtm-autoresearch-1009-forecasts.json.gz"


def pairing(shuffled):
    # Training order is change/stable, world, parser, environment, step.
    idx = np.arange(8192).reshape(2, 2, 4, 8, 64)
    left, right = idx[:, 0], idx[:, 1]
    if shuffled:
        right = np.roll(right, 1, axis=2)
    pairs = np.stack([left, right], -1).reshape(4096, 2)
    np.testing.assert_array_equal(np.sort(pairs.ravel()), np.arange(8192))
    return pairs


def schedule(shuffled):
    rng = np.random.default_rng(100501)
    groups = np.stack([rng.permutation(4096) for _ in range(2)])
    return pairing(shuffled)[groups].reshape(512, 32)


def objective(error, contrast):
    base = error.square().mean()
    if not contrast:
        return base
    a, c = error.reshape(-1, 2).unbind(-1)
    return base + ((a - c) / 2).square().mean()


def train(doc, fn, device, reverse=False, contrast=True, shuffled=False):
    m, d, z = fit.inputs(doc["train"]["x"], device, reverse)
    y = torch.tensor(doc["train"]["y"], device=device, dtype=torch.float32).reshape(-1)
    order = torch.as_tensor(schedule(shuffled), device=device)
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    trace = []
    for ids in order:
        optimizer.zero_grad(set_to_none=True)
        signal = fn(m[ids], d[ids], w)
        error = fit.combine(z[ids], signal) - y[ids]
        loss = objective(error, contrast)
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        trace.append(float(loss.detach()))
    return w.detach(), trace


def check_training(doc):
    run = direct.data.plan.run
    src, key = run.published()
    assert doc["trainSource"] == key
    data = np.array(doc["train"]["x"]).reshape(2, 2, 4, 8, 64, 16)
    for k, v in enumerate(run.versions[:4]):
        left, right = [src["entries"][str(t)] for t in (v, v + 4)]
        assert left["matched"] == right["matched"]
        for i in range(2):
            ids = np.flatnonzero(left["matched"][16 * i : 16 * (i + 1)]) + 16 * i
            assert len(ids) == 8
            for j, g in enumerate(ids):
                a, c = [src["audit"][str(t)][g] for t in (v, v + 4)]
                cut = int(
                    run.paths.divergence(
                        left["cells"][g] | a, right["cells"][g] | c
                    ).min()
                )
                np.testing.assert_array_equal(
                    data[i, 0, k, j, :cut], data[i, 1, k, j, :cut]
                )


def prepare(doc):
    check_training(doc)
    records = {}
    rows = doc["held"]["x"]
    for name in ("paired", "plain", "shuffled", "pairedLinear", "pairedReverse"):
        func = direct.model.linear if name == "pairedLinear" else direct.model.bilinear
        reverse = name == "pairedReverse"

        def fn(m, d, w, f=func):
            return f(m, d, w).sigmoid() - 0.5

        w, trace = train(doc, fn, "cpu", reverse, name != "plain", name == "shuffled")
        m, d, _ = fit.inputs(rows, "cpu", reverse)
        assert not fn(m, torch.zeros_like(d), w).any()
        assert not fn(m, d, torch.zeros_like(w)).any()
        s = fn(m, d, w).numpy()
        p, a = direct.predict(rows, s)
        records[name] = {
            "loss": trace,
            "matrix": w.tolist(),
            "predictions": p.tolist(),
            "discount": a.tolist(),
        }
    return {
        "run": 1009,
        "input": digest(doc),
        "order": [digest(schedule(z).tolist()) for z in (False, True)],
        "outputs": records,
    }


def report():
    frozen = b.fresh.read(PATH)
    assert frozen == prepare(direct.read())
    doc, key, p, w, y, phase = score.inputs()
    for k, v in frozen["outputs"].items():
        p[k] = np.asarray(v["predictions"])
        w[k] = np.asarray(v["discount"])
    masks, visible = gap.visibility(phase)
    for v in p.values():
        np.testing.assert_allclose(
            v[..., 0, :][~visible], v[..., 1, :][~visible], rtol=0, atol=1e-12
        )
    row = score.evaluate(p, w, y, phase, "paired")
    return {
        "run": 1009,
        "input": digest(doc),
        "forecasts": digest(frozen),
        "prior": key,
        "heldTargets": 8192,
        "newTargets": 0,
        "decomposition": {
            k: gap.contrast(p["paired"], p[k], y, masks)
            for k in ("apply", "bilinear", "plain", "shuffled")
        },
        **row,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare(direct.read())
        b.fresh.write(PATH, row)
        print(digest(row))
    else:
        b.decoder.print_report(report())
