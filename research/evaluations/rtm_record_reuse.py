"""R1012–1013. Compare return evidence against time alone and freeze reuse decisions."""

import argparse
import json

import numpy as np
import rtm_record_pair_contrast as paired
import rtm_record_recovered_direct as task
import torch

score, b, digest = task.score, task.b, task.digest
root = task.direct.root
PATH = root / "rtm-autoresearch-1013-forecasts.json.gz"


def clock():
    wait = 0.25
    active = np.zeros(4)
    r = 0.0
    values = []
    for _ in range(64):
        values.append(r)
        r += 0.25 * active[-1]
        active = 0.75 * active + np.r_[wait / 32, 0.25 * active[:-1]]
        wait *= 31 / 32
        assert abs(0.75 + wait + active.sum() + r - 1) < 1e-12
    return np.array(values)


def time_reference():
    run = task.data.plan.run
    archive, key = run.published()
    rows = []
    for v in run.versions:
        item = archive["entries"][str(v)]
        phase = np.array([c["phase"] for c in archive["audit"][str(v)]])
        rows.extend(phase[:16][item["matched"][:16]] >= 3)
    rows = np.stack(rows)
    assert rows.shape == (64, 64)
    np.testing.assert_array_equal(rows[:32], rows[32:])
    return rows.mean(0), key


def prepare():
    doc, old = task.load()
    train, key = time_reference()
    assert key == old["trainSource"]
    ref = b.fresh.read(task.direct.PATH)
    assert (
        digest(ref)
        == "014e89641c7b8120925cfaa1d5c8381c738bcfdaea749d600227ce13872a1f89"
    )
    a = np.array(ref["outputs"]["bilinear"]["discount"])
    state = np.array(doc["held"]["x"])
    x = np.array(old["held"]["x"])
    u, v = 4 * x[..., 7], 4 * x[..., 15]
    r = 2 * state[..., 14:].sum(-1)
    off = 2 * state[..., 6:8].sum(-1)
    assert np.all((r >= 0) & (r <= 1 + 1e-12))
    output = {}
    for k, gate in [
        ("reuse", r),
        ("offGate", off),
        ("priorTime", clock()),
        ("learnedTime", train),
        ("hard", r > 0.5),
    ]:
        weight = (1 - np.clip(gate, 0.0, 1.0)) * a
        p = (v + weight * (u - v)).clip(0, 1)
        output[k] = {"weight": weight.tolist(), "p": p.tolist()}
    return {
        "run": 1013,
        "source": task.DIGEST,
        "forecasts": digest(ref),
        "training": key,
        "clock": clock().tolist(),
        "learnedTime": train.tolist(),
        "r": r.tolist(),
        "outputs": output,
    }


def rank(p, y):
    right = ties = total = steps = 0
    for col, target in zip(p.reshape(-1, 64).T, y.reshape(-1, 64).T, strict=True):
        a = col[target]
        c = col[~target]
        if not len(a) or not len(c):
            continue
        steps += 1
        diff = a[:, None] - c[None, :]
        right += int((diff > 0).sum())
        ties += int((diff == 0).sum())
        total += diff.size
    return {
        "comparisons": total,
        "steps": steps,
        "wins": right,
        "ties": ties,
        "auc": (right + 0.5 * ties) / total,
    }


def identify(p, phase):
    y = phase >= 3
    assert y.shape == p.shape == (2, 4, 8, 2, 64)
    np.testing.assert_array_equal(y[..., 0, :], y[..., 1, :])
    # The optimal time-only Brier loss is mean_t prevalence(t)*(1-prevalence(t)).
    truth = y[..., 0, :].astype(float)
    loss = ((p - y) ** 2).mean((-2, -1))

    def optimum(t):
        return (t * (1 - t)).mean(-1)

    def gain(axes):
        return optimum(truth.mean(axes)) - loss.mean(axes)

    base = float(optimum(truth.mean((0, 1, 2))))
    np.testing.assert_allclose(
        ((truth - truth.mean((0, 1, 2))) ** 2).mean(), base, atol=1e-12, rtol=0
    )
    blocks = gain((1, 2))
    families = gain((0, 2))
    rng = np.random.default_rng(94901)
    draws = []
    for _ in range(100):
        ids = (
            np.arange(2)[None, :, None, None],
            np.arange(4)[None, None, :, None],
            rng.integers(8, size=(500, 2, 4, 8)),
        )
        axes = (1, 2, 3)
        draws.extend(optimum(truth[ids].mean(axes)) - loss[ids].mean(axes))
    bounds = np.quantile(draws, [0.025, 0.975]).tolist()
    order = rank(p, y)
    return {
        "run": 1012,
        "newTargets": 0,
        "heldTargets": 8192,
        "withinTime": order,
        "timeOracle": base,
        "brier": float(loss.mean()),
        "gain": base - float(loss.mean()),
        "bounds": bounds,
        "blocks": blocks.tolist(),
        "families": families.tolist(),
        "pass": bool(
            bounds[0] > 0
            and blocks.min() > 0
            and families.min() > 0
            and order["auc"] > 0.5
        ),
    }


def report():
    row = b.fresh.read(PATH)
    assert row == prepare()
    _, key, p, w, y, phase = score.inputs()
    assert key == row["forecasts"]
    for name, path, k, n in [
        ("paired", paired.PATH, "paired", "1009-contrast"),
        ("state", task.PATH, "recovered", "1011-direct"),
    ]:
        doc = b.fresh.read(path)
        assert (
            digest(doc)
            == json.loads((root / f"rtm-autoresearch-{n}.json").read_bytes())[
                "forecasts"
            ]
        )
        p[name] = np.asarray(doc["outputs"][k]["predictions"])
        w[name] = np.asarray(doc["outputs"][k]["discount"])
    for k, item in row["outputs"].items():
        p[k] = np.asarray(item["p"])
        w[k] = np.asarray(item["weight"])
    _, visible = paired.gap.visibility(phase)
    for v in p.values():
        np.testing.assert_allclose(
            v[..., 0, :][~visible], v[..., 1, :][~visible], rtol=0, atol=1e-12
        )
    return {
        "run": 1013,
        "forecasts": digest(row),
        "heldTargets": 8192,
        "newTargets": 0,
        "identification": identify(np.array(row["r"]), phase),
        **score.evaluate(p, w, y, phase, "reuse"),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row))
    else:
        b.decoder.print_report(report())
