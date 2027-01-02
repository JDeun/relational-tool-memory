"""R1030. Shorten the delay in restoring trust using past and current observations."""

import argparse

import numpy as np
import rtm_record_return_delay as delay
import torch

task = delay.task
pairs, b, digest = task.pairs, task.b, task.digest
episode, prior = pairs.episode, pairs.prior
PATH = pairs.root / "rtm-autoresearch-1030-forecasts.json.gz"


def shrink(d, lag, reverse=False):
    assert lag > 0 and np.all((0 <= d) & (d <= 1))
    a, before = 1 - d[..., lag:], 1 - d[..., :-lag]
    if reverse:
        a, before = before, a
    out = np.ones_like(d)
    out[..., lag:] = np.minimum(
        1, np.divide(a, before, out=np.ones_like(a), where=before > 0)
    )
    return out


def policies(a, r, d):
    return {
        k: (a * g).tolist()
        for k, g in {
            "rapid": shrink(d, 4),
            "short": shrink(d, 1),
            "opposite": shrink(d, 4, True),
            "joint": shrink(r, 4),
            "half": 0.5,
        }.items()
    }


def prepare():
    locked = b.fresh.read(episode.PATH)
    matched = b.fresh.read(pairs.PATH)
    assert digest(locked) == pairs.SOURCE and digest(matched) == task.PRIOR
    record = locked["outputs"]["conditional"]
    row = matched["outputs"]["conditional"]
    data, old = pairs.cal.task.load()
    _, h = pairs.cal.training(old)
    state = (
        torch.tensor(data["held"]["x"], dtype=torch.float64).reshape(
            2, 4, 8, 2, 64, 2, 4, 2
        )
        * 2
    )
    x, f = episode.features(state, h, "conditional")
    e, d = [
        (x @ torch.tensor(record[k]["coef"], dtype=torch.float64)).sigmoid().numpy()
        for k in ("first", "second")
    ]
    np.testing.assert_array_equal(e * d, row["r"])
    np.testing.assert_array_equal(e * (1 - d) * f.numpy(), row["active"])
    return {
        "run": 1030,
        "pairs": policies(np.asarray(row["active"]), np.asarray(row["r"]), d),
        "mixed": policies(*(np.asarray(record[k]) for k in ("weight", "r", "d"))),
    }


def early(d, phase, matched):
    mask, _ = delay.split(phase, 3)
    if matched:
        loss, n = [v.sum((-1, -2)) for v in (d * mask, mask)]
    else:
        loss, n = [v[:, 0].sum(-1) for v in (d * mask, mask)]
    rng = np.random.default_rng(102901)
    draws = []
    for _ in range(100):
        if matched:
            ids = (
                np.arange(2)[None, :, None, None],
                np.arange(4)[None, None, :, None],
                rng.integers(8, size=(500, 2, 4, 8)),
            )
        else:
            ids = (np.arange(4)[None, :, None], rng.integers(8, size=(500, 4, 8)))
        count = n[ids].reshape(500, -1).sum(-1)
        sums = loss[ids].reshape(500, -1).sum(-1)
        draws.append(np.divide(sums, count, out=np.full(500, -1.0), where=count > 0))
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()
    changed = float(d[phase == 1].mean())
    return {
        "n": int(n.sum()),
        "gain": float(loss.sum() / n.sum()),
        "bounds": bounds,
        "changed": changed,
        "pass": bool(bounds[0] > 0 and changed >= 0),
    }


def expand(p, weights):
    for k, v in weights.items():
        p[k] = (p["apply"] + np.array(v) * (p["ignore"] - p["apply"])).clip(0, 1)


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    _, p, w, _, _, y, phase, key = pairs.inputs()
    assert key == task.PRIOR
    expand(p, doc["pairs"])
    _, visible = pairs.cal.reuse.paired.gap.visibility(phase)
    for k, v in doc["pairs"].items():
        w[k] = np.array(v)
        for value in (p[k], w[k]):
            np.testing.assert_allclose(
                value[..., 0, :][~visible],
                value[..., 1, :][~visible],
                atol=1e-12,
                rtol=0,
            )
    one = early((p["conditional"] - y) ** 2 - (p["rapid"] - y) ** 2, phase, True)
    a = pairs.cal.score.evaluate(p, w, y, phase, "rapid")
    _, mixed = episode.existing()
    for k, v in b.fresh.read(episode.PATH)["outputs"].items():
        if k != "single":
            mixed[k] = np.asarray(v["tool"])
            mixed[k + "_reuse"] = np.asarray(v["reuse"])
    expand(mixed, doc["mixed"])
    out, state = prior.targets()
    two = early(
        (mixed["conditional"] - out) ** 2 - (mixed["rapid"] - out) ** 2, state, False
    )
    c = prior.outcome(mixed, out, state, "rapid")
    return {
        "run": 1030,
        "forecasts": digest(doc),
        "newTargets": 0,
        "heldTargets": 12288,
        "pairs": a,
        "mixed": c,
        "diagnostic": {"pairs": one, "mixed": two, "pass": one["pass"] and two["pass"]},
        "pass": a["pass"] and c["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc))
    else:
        b.decoder.print_report(report())
