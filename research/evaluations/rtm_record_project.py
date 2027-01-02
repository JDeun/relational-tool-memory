"""R1022. Learn a projected discount target using only training-world interventions."""

import argparse

import numpy as np
import rtm_record_common_limit as common
import torch

limit = common.prior.limit
cal = limit.cal
b, root, digest = cal.b, cal.root, cal.digest
direct = cal.task.direct
PATH = root / "rtm-autoresearch-1022-forecasts.json.gz"


def pairing():
    run = cal.task.data.plan.run
    archive, key = run.published()
    visible = np.zeros((2, 4, 8, 64), bool)
    phase = np.zeros((2, 2, 4, 8, 64), int)
    for family, v in enumerate(run.versions[:4]):
        left, r = [archive["entries"][str(a)] for a in (v, v + 4)]
        assert left["matched"] == r["matched"]
        for group in range(2):
            ids = (
                np.flatnonzero(left["matched"][group * 16 : (group + 1) * 16])
                + 16 * group
            )
            assert len(ids) == 8
            for j, g in enumerate(ids):
                x, z = [archive["audit"][str(a)][g] for a in (v, v + 4)]
                phase[group, :, family, j] = np.stack([x["phase"], z["phase"]])
                cut = run.paths.divergence(
                    left["cells"][g] | x, r["cells"][g] | z
                ).min()
                visible[group, family, j] = np.arange(64) >= cut
    assert not visible[1].any() and not phase[1].any()
    return visible, phase, key


def project(u, v, q, t):
    # The baseline q is retained when moving the record changes nothing.
    return np.where(u == v, q, common.project(v, u, t))


def targets(old):
    visible, phase, key = pairing()
    assert old["trainSource"] == key
    shape = phase.shape
    x = np.asarray(old["train"]["x"]).reshape(*shape, 16)
    y = np.asarray(old["train"]["y"]).reshape(shape)
    np.testing.assert_array_equal(x[:, 0][~visible], x[:, 1][~visible])
    u, v, q = 4 * x[..., 7], 4 * x[..., 15], 4 * x[..., 10:12].sum(-1)
    target = np.where(visible[:, None], y, y.mean(1, keepdims=True))
    teacher = project(u, v, q, target)
    single = project(u, v, q, y)
    np.testing.assert_array_equal(teacher[:, 0][~visible], teacher[:, 1][~visible])
    changed = np.abs(teacher[:, 0] - single.mean(1)) > 1e-12
    return {
        "teacher": teacher.ravel(),
        "single": single.ravel(),
        "cause": (phase == 1).astype(float).ravel(),
        "scale": ((u - v) ** 2).ravel(),
    }, int((changed & ~visible).sum())


def fit(doc, labels, kind):
    m, d, z = cal.task.fit.inputs(doc["train"]["x"], "cpu", "recovered")
    y = torch.tensor(
        labels[kind if kind in ("single", "cause") else "teacher"], dtype=torch.float32
    )
    scale = (
        torch.tensor(labels["scale"], dtype=torch.float32)
        if kind == "weighted"
        else torch.ones_like(y)
    )
    w = torch.zeros(8, 8, requires_grad=True)
    order = torch.tensor(doc["order"])
    optimizer = torch.optim.Adam([w], lr=0.01)
    fn = direct.model.linear if kind == "linear" else direct.model.bilinear
    losses = []
    for ids in order:
        optimizer.zero_grad(set_to_none=True)
        s = fn(m[ids], d[ids], w).sigmoid() - 0.5
        loss = ((z[ids, 2] + 2 * s - y[ids]).square() * scale[ids]).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        losses.append(float(loss.detach()))
    m, d, _ = cal.task.fit.inputs(doc["held"]["x"], "cpu", "recovered")
    signal = fn(m, d, w.detach()).sigmoid() - 0.5
    assert not fn(m, torch.zeros_like(d), w.detach()).any()
    assert not fn(m, d, torch.zeros_like(w)).any()
    return signal.numpy(), {"matrix": w.detach().tolist(), "loss": losses}


def prepare():
    doc, old = cal.task.load()
    labels, n = targets(old)
    x = np.array(old["held"]["x"])
    u, v, q = 4 * x[..., 7], 4 * x[..., 15], 4 * x[..., 10:12].sum(-1)
    outputs = {}
    for kind in ("teacher", "single", "cause", "linear", "weighted"):
        s, info = fit(doc, labels, kind)
        raw = q + 2 * s.reshape(q.shape)
        a = raw.clip(0, 1)
        p = (v + a * (u - v)).clip(0, 1)
        outputs["project_" + kind] = info | {
            "discount": a.tolist(),
            "p": p.tolist(),
            "below": int((raw < 0).sum()),
            "above": int((raw > 1).sum()),
        }
    return {
        "run": 1022,
        "source": cal.task.DIGEST,
        "differentHiddenPairs": n,
        "labels": digest({k: v.tolist() for k, v in labels.items()}),
        "outputs": outputs,
    }


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    _, p, w, _, _, y, phase, ref = limit.inputs()
    sizes = {}
    masks, visible = cal.reuse.paired.gap.visibility(phase)
    for k, record in doc["outputs"].items():
        p[k] = np.array(record["p"])
        w[k] = np.array(record["discount"])
        np.testing.assert_allclose(
            p[k][..., 0, :][~visible], p[k][..., 1, :][~visible], atol=1e-12, rtol=0
        )
        sizes[k] = {n: record[n] for n in ("below", "above")}
    primary = "project_teacher"
    parts = cal.reuse.paired.gap.contrast(p[primary], p["project_single"], y, masks)
    return {
        "run": 1022,
        "newTargets": 0,
        "heldTargets": 8192,
        "forecasts": digest(doc),
        "prior": ref["forecasts"],
        "differentHiddenPairs": doc["differentHiddenPairs"],
        "vsSingle": parts,
        "clipped": sizes,
        **cal.score.evaluate(p, w, y, phase, primary),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row), row["differentHiddenPairs"])
    else:
        b.decoder.print_report(report())
