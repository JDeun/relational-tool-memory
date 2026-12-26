"""R1724. Freeze both Qwen readouts before signed target requests."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_reply_adjust as fit
import rtm_trust_cause_reply_discount as earlier
import rtm_trust_cause_reply_panel as panel
import torch

seal, net = fit.seal, fit.net
WEIGHTS = "dfdb285d813ed1f4afb47f6f7b02a4f9d5bb541b03fe9ca753ba28233f6c14d7"
OLD = "7a952153cc2d861c9fe0486347c8ae210e82bbbd5acafc0f3947b22736d901f8"
PATH = seal.root / "rtm-autoresearch-1724-frozen.npz"
TIMES = seal.root / "rtm-autoresearch-1724-times.json"
LEGACY = ("internal", "direct", "permuted")


def matrices(path, lock):
    assert seal.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.ARMS
        return dict(zip(net.KINDS, torch.from_numpy(f["matrix"]), strict=True))


@torch.no_grad()
def legacy(reader, x, mat, ids):
    def discount(x, score):
        omitted, current = (2 * x).reshape(-1, 2, 4, 2).unbind(dim=1)
        a = earlier.trial.conditional(current)
        d = a - earlier.trial.conditional(omitted)
        w = (-d.sign() * (score[:, 1] - score[:, 2])).tanh().clamp_min(0)
        live = (
            (current[:, 1:3].sum(-1) > 0).all(-1)
            & (omitted[:, 1:3].sum((1, 2)) > 0)
            & (abs(d) > 1e-12)
        )
        w = torch.where(live, w, 0.0)
        c = earlier.trial.conditional(earlier.revise(x, score))
        torch.testing.assert_close(a - w * d, c, atol=1e-10, rtol=0)
        p = current[..., 1].sum(-1)
        return p + w * (omitted[..., 1].sum(-1) - p)

    out = []
    times = {}
    for k in LEGACY:
        start = perf_counter()
        pieces = []
        for rows in x.reshape(-1, 16).split(128):
            z = net.base.write(rows, mat[k])
            pieces.append(discount(rows, reader.score(z, k)))
        out.append(torch.cat(pieces).reshape(2, -1))
        times[k] = perf_counter() - start
        print("legacy", k, times[k], flush=True)
    errors = {}
    for i in range(2):
        rows = x[i, ids]
        z = net.base.write(rows, mat["internal"])
        raw = reader.full(net.corners(z))
        target = discount(rows, net.joint(raw) / reader.scale[False])
        errors[f"legacy{i}"] = float(abs(target - out[0][i, ids]).max())
    assert max(errors.values()) <= 1e-8
    return torch.stack(out).numpy(), times, errors


def prepare(path):
    doc = panel.b.fresh.read(panel.OBS)
    key = panel.digest(doc)
    assert tuple(it["version"] for it in doc["entries"]) == panel.VERSIONS
    pair_lock = seal.sha(panel.PATH)
    with np.load(panel.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key
    _, seen, _, held = fit.hist.inputs(panel.PATH, pair_lock)
    x = fit.encode(held)
    weights = matrices(fit.PATH, WEIGHTS)
    old = matrices(earlier.PATH, OLD)
    start = perf_counter()
    reader = net.Reader(path)
    times = {"model": perf_counter() - start}
    before = reader.base.net.ordinary()
    values, times["read"] = fit.infer(reader, x, weights)
    assert values[:, :, ~seen].abs().max() <= 1e-10
    ids, checks = fit.verify(reader, x, weights["internal"], values)
    preds, times["legacy"], extra = legacy(reader, x, old, ids)
    checks.update(extra)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "archive": np.array(key),
        "pairs": np.array(pair_lock),
        "weights": np.array(WEIGHTS),
        "old": np.array(OLD),
        "names": np.array(fit.ARMS),
        "legacy": np.array(LEGACY),
        "offset": values.numpy(),
        "previous": preds,
        "checks": np.array(json.dumps(checks, sort_keys=True)),
        "ordinary": np.array([6, 248320, 0]),
        "ids": ids.numpy(),
    }, times


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    doc, times = prepare(args.model)
    fit.hist.train.training.trial.fit.save(doc, times, PATH, TIMES, 1724)
