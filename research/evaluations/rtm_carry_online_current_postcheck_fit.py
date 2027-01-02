"""R2193–2194. Fit response strength for a fixed error-only query policy."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_postcheck as data
import torch

model = data.model
fit = data.fit
FIT = fit.FIT
NAMES = (*FIT, "relationOff", "rotate")
PATH = data.PATH.with_name("rtm-autoresearch-2194-postcheck.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2193-postcheck-weights.npz")
TIME = PATH.with_suffix(".json")


def predict(p, q, s):
    return (q + s.tanh() * (q - p)).clamp(0.0, 1.0)


def train(reader, doc, kind):
    w = (
        torch.zeros(1, dtype=torch.float64)
        if kind == "constant"
        else model.policy.policy.initial(kind)
    ).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    y = data.trial.inputs.pair.base.training_targets()
    x, use, p, q = [torch.from_numpy(doc[k]) for k in ("x", "use", "base", "keep")]
    path_w = torch.from_numpy(data.anchor.select.WEIGHT)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        mask = use[i]
        if mask.any():
            s = fit.scores(reader, x[i][mask], kind, w)
            value = predict(p[i][mask], q[i][mask], s)
            pred = q[i].masked_scatter(mask, value)
        else:
            pred = q[i] + 0 * w.sum()
        loss = path_w @ ((pred - y[i]) ** 2).sum(-1)
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach().numpy(), np.array(losses)


@torch.no_grad()
def evaluate(reader, doc, w, times):
    x, use, p, q = [
        torch.from_numpy(doc["test_" + k]) for k in ("x", "use", "base", "keep")
    ]
    rows = x[use]
    times["rows"] = len(rows)
    probe = rows[torch.linspace(0, len(rows) - 1, 16).long()]
    checks = model.audit(reader, probe, torch.from_numpy(w["internal"]))
    scores = []
    for k in NAMES:
        a = torch.from_numpy(w[k if k in FIT else "internal"])
        start = perf_counter()
        v = torch.cat([fit.scores(reader, b, k, a) for b in rows.split(256)])
        times["read"][k] = perf_counter() - start
        print("read", k, times["read"][k], len(v), flush=True)
        assert v.isfinite().all()
        if k == "relationOff":
            assert v.abs().max() < 1e-10
            v.zero_()
        scores.append(torch.zeros_like(q).masked_scatter(use, v))
    s = torch.stack(scores)
    values = predict(p[None], q[None], s)
    assert torch.equal(values[NAMES.index("relationOff")], q)
    return {
        "names": np.array(NAMES),
        "source": w["source"],
        "weights": np.array(model.sha(WEIGHTS)),
        "scores": s.numpy(),
        "forecast": values.numpy(),
        "checks": checks,
    }


def main(path, lock):
    doc = data.load(lock)
    times = {"train": {}, "read": {}}
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    times["setup"] = perf_counter() - start
    w = {
        "source": np.array(lock),
        "schedule": model.order().numpy(),
        "names": np.array(FIT),
        "scale": np.array(reader.scale[False]),
        "prompt": np.array(model.net.base.PROMPT),
        "ids": np.array(model.net.base.IDS),
    }
    for k in FIT:
        start = perf_counter()
        w[k], w[k + "_loss"] = train(reader, doc, k)
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    model.save(WEIGHTS, w)
    result = evaluate(reader, doc, w, times)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    result["ordinary"] = np.array([6, 0])
    model.save(PATH, result)
    if not TIME.exists():
        TIME.write_text(
            json.dumps(times, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]), sys.argv[2])
