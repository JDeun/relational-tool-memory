"""R2206–2208. Subtract the arrival reading of the same experience."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_postcheck_fit as prior
import torch

model = prior.model
data = prior.data
FIT = prior.FIT
NAMES = prior.NAMES
PATH = data.PATH.with_name("rtm-autoresearch-2208-arrival.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2207-arrival-weights.npz")
TIME = PATH.with_suffix(".json")


def pairs(x, use):
    """Each active path is a suffix. Inactive paths never read a reference."""
    assert use.dtype == bool and x.shape == (*use.shape, 2, 8)
    assert not (use[..., :-1] & ~use[..., 1:]).any()
    i, j, t = np.nonzero(use)
    first = use.argmax(-1)[i, j]
    assert (first <= t).all()
    now = x[i, j, t]
    ref = x[i, j, first]
    np.testing.assert_array_equal(now[:, 0], ref[:, 0])
    np.testing.assert_allclose(now[:, 1, 6], (t - first) / 63, rtol=0, atol=1e-14)
    return torch.from_numpy(np.stack([now, ref], axis=1))


def batch(doc, key, pair_builder=pairs):
    use = doc[key + "use"]
    rows = pair_builder(doc[key + "x"], use)
    return rows, *(torch.from_numpy(doc[key + k]) for k in ("use", "base", "keep"))


def grouped(ref):
    rows, use, p, q = ref
    groups = rows.split(use.sum((1, 2)).tolist())
    return groups, use, p, q


def train(reader, ref, y, kind, *, first=None):
    standard = grouped(ref)
    initial = standard if first is None else grouped(first)
    w = (
        torch.zeros(1, dtype=ref[0].dtype)
        if kind == "constant"
        else model.policy.policy.initial(kind)
    ).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    path_w = torch.from_numpy(data.anchor.select.WEIGHT)
    losses = []
    for step, i in enumerate(model.order().tolist()):
        groups, use, p, q = initial if step < len(y) else standard
        opt.zero_grad(set_to_none=True)
        mask = use[i]
        if len(groups[i]):
            now, start = data.fit.scores(reader, groups[i], kind, w).unbind(-1)
            pred = q[i].masked_scatter(
                mask, prior.predict(p[i][mask], q[i][mask], now - start)
            )
        else:
            pred = q[i] + 0 * w.sum()
        loss = path_w @ ((pred - y[i]) ** 2).sum(-1)
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach().numpy(), np.array(losses)


@torch.no_grad()
def evaluate(reader, ref, w, times, weights_path=WEIGHTS):
    rows, use, p, q = ref
    times["pairs"] = len(rows)
    sample = rows[torch.linspace(0, len(rows) - 1, 16).long()].flatten(0, 1)
    checks = model.audit(reader, sample, torch.from_numpy(w["internal"]))
    raw = []
    for k in NAMES:
        a = torch.from_numpy(w[k if k in FIT else "internal"])
        start = perf_counter()
        v = torch.cat([data.fit.scores(reader, b, k, a) for b in rows.split(128)])
        times["read"][k] = perf_counter() - start
        print("read", k, times["read"][k], v.shape, flush=True)
        assert v.isfinite().all()
        raw.append(v)
    raw = torch.stack(raw)
    d = raw[:, :, 0] - raw[:, :, 1]
    assert raw[NAMES.index("relationOff")].abs().max() < 1e-10
    assert not d[NAMES.index("constant")].any()
    d[NAMES.index("relationOff")].zero_()
    same = rows[:, 0, 1, 6] == 0
    assert d[:, same].abs().max() < 1e-10
    d[:, same] = 0
    s = torch.zeros((len(NAMES), *q.shape), dtype=q.dtype)
    s[:, use] = d
    values = prior.predict(p[None], q[None], s)
    assert torch.equal(values[NAMES.index("relationOff")], q)
    return {
        "raw": raw.numpy(),
        "forecast": values.numpy(),
        "names": np.array(NAMES),
        "checks": checks,
        "weights": np.array(model.sha(weights_path)),
        "source": w["source"],
    }


def main(
    path,
    lock,
    *,
    pair_builder=pairs,
    weights_path=WEIGHTS,
    output=PATH,
    first_pass=None,
):
    timing = output.with_suffix(".json")
    doc = data.load(lock)
    train_set = batch(doc, "", pair_builder)
    y = data.trial.inputs.pair.base.training_targets()
    times = {"train": {}, "read": {}, "trainPairs": len(train_set[0])}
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
    first = None
    if first_pass is not None:
        source, first = first_pass
        w["firstPass"] = np.array(source)
        times["firstPairs"] = len(first[0])
        assert len(first[0]) == len(train_set[0])
    for k in FIT:
        start = perf_counter()
        w[k], w[k + "_loss"] = train(reader, train_set, y, k, first=first)
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    model.save(weights_path, w)
    predictions = evaluate(
        reader, batch(doc, "test_", pair_builder), w, times, weights_path
    )
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    predictions["ordinary"] = np.array([6, 0])
    model.save(output, predictions)
    if not timing.exists():
        timing.write_text(
            json.dumps(times, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]), sys.argv[2])
