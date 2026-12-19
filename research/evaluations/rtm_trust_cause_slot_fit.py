"""R1784. Fit shared episode writes; evaluate identical-weight order interventions."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_slot_net as net
import torch

fit, data, reader = net.fit, net.data, net.data.reader
LOCK = "5c3eed490d01d5182c59ace1b4b05468451b7af3ee330087ea3716acf6c758fd"
PATH = reader.root / "rtm-autoresearch-1784-slots.npz"
TIMES = reader.root / "rtm-autoresearch-1784-times.json"


@torch.no_grad()
def infer(model, rows, weights):
    flat = rows.reshape(-1, 73)
    times = {}
    out = []
    for k in net.ARMS:
        start = perf_counter()
        w = weights.get(k, weights["internal"])
        z = torch.cat([net.forecast(model, b, w, k) for b in flat.split(128)])
        assert z.isfinite().all() and z.min() >= 0 and z.max() <= 1 + 1e-12
        times[k] = perf_counter() - start
        if k in ("no_episode", "no_relation"):
            torch.testing.assert_close(
                z, 2 * flat[:, :8].reshape(-1, 4, 2), atol=1e-10, rtol=0
            )
        out.append(z[..., 1].sum(-1).reshape(2, 256, 64))
        print("read", k, times[k], flush=True)
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    checks = {}
    w = weights["internal"]
    for j in (0, 1):
        v = rows[j, ids]
        z = net.writes(v, w, "internal")
        raw = model.full(net.corners(z))
        expected = fit.revise(v, net.net.joint(raw) / model.scale[False])
        cached = net.forecast(model, v, w, "internal")
        checks[f"raw{j}"] = float((raw - model.logits(net.corners(z))).abs().max())
        checks[f"joint{j}"] = float((expected - cached).abs().max())
        checks[f"restore{j}"] = float(
            (cached[..., 1].sum(-1) - out[0][j].flatten()[ids]).abs().max()
        )
    assert max(checks.values()) <= 1e-8
    assert max(checks["restore0"], checks["restore1"]) <= 1e-10
    # Withdraw each past slot independently in rows with a complete history.
    selected = flat[flat[:, 72] == 7][:64]
    assert len(selected) == 64
    original = net.writes(selected, w, "internal")
    ref = model.score(original, "internal")
    errors = []
    changed = []
    for i in range(7):
        x = selected.clone()
        region = slice(8 + 8 * i, 16 + 8 * i)
        x[:, region] = 0
        erased = net.writes(x, w, "internal")
        wanted = original.clone()
        wanted[..., i] = 0
        assert torch.equal(erased, wanted)
        changed.append(float((model.score(erased, "internal") - ref).abs().max()))
        x[:, region] = selected[:, region]
        replay = net.writes(x, w, "internal")
        assert torch.equal(replay, original)
        errors.append(float((model.score(replay, "internal") - ref).abs().max()))
    assert max(errors) <= 1e-10
    return torch.stack(out), times, ids, checks, np.array([changed, errors])


def prepare(path):
    assert reader.sha(data.PATH) == LOCK and reader.sha(data.old.PATH) == data.LINK
    train, held, x, rows = data.inputs()
    a, b = fit.masks(train)
    m = fit.moments(fit.coefficients(train[1], train[2], a))
    _, y, order = fit.net.base.training()
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start}
    before = model.base.net.ordinary()
    probe = np.array(net.probe(model))
    with patch.object(fit, "forecast", net.forecast):
        results = [fit.fit(model, k, x, m, y, order) for k in fit.net.KINDS]
    ws, losses, first, elapsed = zip(*results, strict=True)
    times["fit"] = dict(zip(fit.net.KINDS, elapsed, strict=True))
    weights = dict(zip(fit.net.KINDS, ws, strict=True))
    p, times["read"], ids, checks, withdraw = infer(model, rows, weights)
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    assert torch.isfinite(p).all()
    with np.load(data.old.PATH, allow_pickle=False) as f:
        for key, v in (
            ("trainMask", a),
            ("heldMask", b),
            ("order", order),
            ("ids", ids),
        ):
            np.testing.assert_array_equal(f[key], v)
    count = held[1]
    prob = p.numpy()
    mask = count < 1
    values = prob[:, :, mask]
    np.testing.assert_allclose(
        values, np.broadcast_to(held[3][:2, mask], values.shape), atol=1e-10, rtol=0
    )
    for name in ("latest", "reverse"):
        np.testing.assert_allclose(
            prob[net.ARMS.index(name)][:, count <= 1],
            prob[0][:, count <= 1],
            rtol=0,
            atol=1e-10,
        )
    return {
        "names": np.array(fit.ARMS),
        "training": np.array(fit.early.seal.hist.TRAIN),
        "held": np.array(data.old.data.HELD),
        "policy": np.array(fit.POLICY),
        "slots": np.array(LOCK),
        "matrix": torch.stack(ws).numpy(),
        "losses": np.array(losses),
        "firstGrad": np.array(first),
        "order": order.numpy(),
        "trainMask": a,
        "heldMask": b,
        "prob": prob[: len(fit.ARMS)],
        "extra": prob[len(fit.ARMS) :],
        "extraNames": np.array(net.ARMS[len(fit.ARMS) :]),
        "ids": ids.numpy(),
        "checks": np.array(list(checks.values())),
        "checkNames": np.array(list(checks)),
        "ordinary": np.array([6, 248320, 0]),
        "withdraw": withdraw,
        "scale": np.array([model.scale[False], model.scale[True]]),
        "probe": probe,
        "prompt": np.array(net.PROMPT),
        "mass": model.base.mass.numpy(),
        "positions": np.array(net.POSITIONS),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1784)
