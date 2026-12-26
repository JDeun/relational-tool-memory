"""R1032. Predict the sign of the request-specific Brier benefit using training labels only."""

import argparse
import json

import numpy as np
import rtm_record_episode_limit as bound
import torch

early, b, digest = bound.early, bound.b, bound.digest
pairs, prior = early.pairs, early.prior
PATH = pairs.root / "rtm-autoresearch-1032-forecasts.json.gz"


def benefit(u, v, y):
    return (u - v) * (2 * y - u - v)


def features(state, h, record):
    x, f = early.episode.features(state, h, "conditional")
    e, d = [
        (x @ torch.tensor(record[k]["coef"], dtype=torch.float64)).sigmoid()
        for k in ("first", "second")
    ]
    off, v = state[..., 1].sum(-1).clamp(0, 1).unbind(-1)
    alpha = e * (1 - d) * f
    u = v + alpha * (off - v)
    sign = (u - v).sign()
    return (
        torch.stack(
            [
                torch.ones_like(v),
                2 * v - 1,
                2 * u - 1,
                sign,
                (u - v).abs(),
                sign * (u + v - 1),
                e,
                d,
                f,
            ],
            -1,
        ),
        u,
        v,
        alpha,
    )


def select(x, mode):
    z = x.clone()
    if mode == "blind":
        z[..., 1:6] = 0
    if mode == "constant":
        z[..., 1:] = 0
    return z


def fit(rows, gain, mode):
    y = (gain > 0).double()
    weight = gain.abs() if mode != "equal" else (gain != 0).double()
    weight = weight / weight.mean()
    x = select(rows, mode)
    w = torch.zeros(9, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.03)
    losses = []
    for _ in range(512):
        opt.zero_grad(set_to_none=True)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                x @ w, y, weight=weight
            )
            + 0.001 * w.square().sum()
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert np.isfinite(losses).all()
    return w.detach(), losses


def prepare():
    old = b.fresh.read(early.episode.PATH)
    assert digest(old) == pairs.SOURCE
    doc = b.fresh.read(pairs.PATH)
    assert digest(doc) == early.task.PRIOR
    record = old["outputs"]["conditional"]
    train, mixed = early.episode.hist.states()
    data = b.fresh.read(pairs.cal.task.data.PATH)
    assert digest(data) == pairs.cal.task.DIGEST
    held = (
        torch.tensor(data["held"]["x"], dtype=torch.float64).reshape(
            2, 4, 8, 2, 64, 2, 4, 2
        )
        * 2
    )
    y = torch.tensor(data["train"]["y"], dtype=torch.float64).reshape(128, 64)
    lock = b.fresh.read(pairs.cal.PATH)
    assert digest(lock) == prior.study.CALIBRATION
    h = torch.tensor(lock["h"], dtype=torch.float64)
    x, u, v, _ = features(train, h, record)
    gain = benefit(u, v, y)
    torch.testing.assert_close(
        gain, (v - y).square() - (u - y).square(), rtol=0, atol=1e-12
    )
    controls = {}
    for kind in ("utility", "blind", "constant", "equal"):
        w, loss = fit(x, gain, kind)
        controls[kind] = {"coef": w.tolist(), "loss": loss}
    outputs = {}
    for k, state, ref in (
        ("pairs", held, doc["outputs"]["conditional"]["active"]),
        ("mixed", mixed, record["weight"]),
    ):
        z, u, v, a = features(state, h, record)
        np.testing.assert_allclose(a.numpy(), ref, rtol=0, atol=1e-12)
        choices = {}
        for kind, meta in controls.items():
            w = torch.tensor(meta["coef"], dtype=torch.float64)
            prob = (select(z, kind) @ w).sigmoid()
            choices[kind] = (a * (prob > 0.5)).tolist()
            if kind == "utility":
                choices["continuous"] = (a * prob).tolist()
        outputs[k] = choices
    return {
        "run": 1032,
        "source": pairs.SOURCE,
        "controls": controls,
        "outputs": outputs,
        "trainingTies": int((gain == 0).sum()),
    }


def report():
    locked = b.fresh.read(PATH)
    assert locked == prepare()
    old = b.fresh.read(early.PATH)
    ref = json.loads((pairs.root / "rtm-autoresearch-1030-early.json").read_bytes())
    assert digest(old) == ref["forecasts"] == bound.SOURCE
    _, p, w, _, _, y, phase, key = pairs.inputs()
    assert key == early.task.PRIOR
    _, visible = pairs.cal.reuse.paired.gap.visibility(phase)
    decisions = old["pairs"] | locked["outputs"]["pairs"]
    early.expand(p, decisions)
    for k, v in decisions.items():
        w[k] = np.array(v)
        for t in (w[k], p[k]):
            np.testing.assert_allclose(
                t[..., 0, :][~visible], t[..., 1, :][~visible], atol=1e-12, rtol=0
            )
    first = pairs.cal.score.evaluate(p, w, y, phase, "utility")
    _, mixed = early.episode.existing()
    for k, v in b.fresh.read(early.episode.PATH)["outputs"].items():
        if k != "single":
            mixed[k] = np.asarray(v["tool"])
            mixed[k + "_reuse"] = np.asarray(v["reuse"])
    early.expand(mixed, old["mixed"] | locked["outputs"]["mixed"])
    target, state = prior.targets()
    second = prior.outcome(mixed, target, state, "utility")
    counts = {}
    for name, item in (("pairs", first), ("mixed", second)):
        assert all(item["brier"][k] == v for k, v in ref[name]["brier"].items())
        counts[name] = {
            k: int(np.count_nonzero(v)) for k, v in locked["outputs"][name].items()
        }
    return {
        "run": 1032,
        "newTargets": 0,
        "heldTargets": 12288,
        "forecasts": digest(locked),
        "nonzero": counts,
        "pairs": first,
        "mixed": second,
        "pass": first["pass"] and second["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc), doc["trainingTies"])
    else:
        b.decoder.print_report(report())
