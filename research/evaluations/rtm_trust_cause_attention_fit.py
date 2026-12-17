"""R1669. Fit five matched readouts on R1039, lock forecasts before scoring."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_attention as net
import torch

seal = net.seal
PATH = seal.root / "rtm-autoresearch-1669-attention.npz"
TIMES = seal.root / "rtm-autoresearch-1669-times.json"
EXTRA = ("no_episode", "same_tangent", "no_relation")
ARMS = net.KINDS + EXTRA


def forecast(reader, x, w, kind):
    z = net.write(x, w)
    if kind in ("no_episode", "no_relation"):
        z = z * z.new_tensor([kind == "no_relation", kind == "no_episode"])
        kind = "internal"
    if kind in ("same_tangent", "same_mixed"):
        kind = kind.removeprefix("same_")
    return getattr(reader, "revise", net.revise)(x, reader.score(z, kind))


def state_loss(out, state):
    return (out.sum(-1) - state).square().sum(1).mean()


def fit(reader, x, y, order, kind, initial=None, state=None):
    w = (
        torch.zeros((2, 8, 8), dtype=torch.float64)
        if initial is None
        else initial.clone()
    ).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, ids in enumerate(order):
        opt.zero_grad(set_to_none=True)
        out = forecast(reader, x[ids], w, kind)
        if i == 0:
            torch.testing.assert_close(
                out, 2 * x[ids, 8:].reshape(-1, 4, 2), atol=1e-10, rtol=0
            )
        loss = (out[:, :, 1].sum(1) - y[ids]).square().mean()
        if state is not None:
            loss = loss + 0.25 * getattr(reader, "state_loss", state_loss)(
                out, state[ids]
            )
        loss.backward()
        assert torch.isfinite(w.grad).all()
        opt.step()
        trace.append(loss.item())
    assert torch.isfinite(w).all() and w.norm() > 0
    return w.detach(), trace


@torch.no_grad()
def infer(reader, x, w, kind):
    return torch.cat([forecast(reader, batch, w, kind) for batch in x.split(128)])


def prepare(
    path,
    reader_type=net.Reader,
    kinds=net.KINDS,
    arms=ARMS,
    initial=None,
    state=None,
    *,
    transform=None,
):
    x, y, order = net.training()
    items, _, key = seal.load()
    held = torch.tensor([e["x"] for e in items], dtype=torch.float64).reshape(-1, 16)
    assert len(held) == 16384
    if transform is not None:
        x, held = transform(x), transform(held)
    start = perf_counter()
    reader = reader_type(path)
    elapsed = {"model": perf_counter() - start, "fit": {}, "read": {}}
    before = reader.base.net.ordinary()
    weights = {}
    forecasts = []
    logs = []
    for kind in kinds:
        start = perf_counter()
        weights[kind], loss = fit(reader, x, y, order, kind, initial, state)
        elapsed["fit"][kind] = perf_counter() - start
        logs.append(loss)
        print("fit", kind, loss[0], loss[-1], elapsed["fit"][kind], flush=True)
    for kind in arms:
        w = weights.get(kind, weights["internal"])
        start = perf_counter()
        out = infer(reader, held, w, kind)
        elapsed["read"][kind] = perf_counter() - start
        print("read", kind, elapsed["read"][kind], flush=True)
        forecasts.append(out)
    pred = torch.stack(forecasts)
    assert pred.min() >= 0 and pred.max() <= 1 + 1e-12
    torch.testing.assert_close(
        pred.sum((-1, -2)), torch.ones_like(pred[..., 0, 0]), rtol=0, atol=1e-10
    )
    torch.testing.assert_close(
        pred[-1], 2 * held[:, 8:].reshape(-1, 4, 2), rtol=0, atol=1e-10
    )
    torch.testing.assert_close(
        pred[:, ::64], pred[-1:, ::64].expand_as(pred[:, ::64]), rtol=0, atol=1e-10
    )
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    checks = reader.check(held[ids], weights["internal"])
    replay = infer(reader, held[ids], weights["internal"], "internal")
    torch.testing.assert_close(replay, pred[0, ids], rtol=0, atol=1e-10)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    doc = {
        "names": np.array(arms),
        "training": np.array(seal.fixed.direct.SOURCE),
        "matrix": torch.stack(list(weights.values())).numpy(),
        "losses": np.array(logs),
        "source": np.array(key),
        "joint": pred.numpy(),
        "checkRows": ids.numpy(),
        "checks": np.array(json.dumps(checks, sort_keys=True)),
        "ordinary": np.array([6, 248320, 0]),
    }
    return doc, elapsed


def save(doc, elapsed, path, times, run):
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(path, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    if not times.exists():
        with times.open("x") as f:
            json.dump(
                {
                    "run": run,
                    "threads": 4,
                    "source": seal.sha(path),
                    "seconds": elapsed,
                },
                f,
                sort_keys=True,
                indent=2,
            )
            f.write("\n")
    print(seal.sha(path))


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, elapsed = prepare(Path(sys.argv[1]))
    save(doc, elapsed, PATH, TIMES, 1669)
