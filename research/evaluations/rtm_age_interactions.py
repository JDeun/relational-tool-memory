"""R1061. Separate additive replay from combinations of observed rechecks."""

import argparse
import json

import numpy as np
import rtm_age_active_limit as limit
import rtm_age_shapley as attribution
import rtm_record_return_transfer_score as mixed
import rtm_retention_score as pairs
import torch

replay, b, size = attribution.replay, attribution.b, attribution.SIZE
PATH = replay.root / "rtm-autoresearch-1061-orders.json.gz"


def transform(p, inverse=False):
    out = np.ascontiguousarray(p).copy()
    assert out.shape[1:] == (256, 64)
    for i in range(8):
        part = out.reshape(len(out), -1, 2, 1 << i, 64)
        if inverse:
            part[:, :, 1] += part[:, :, 0]
        else:
            part[:, :, 1] -= part[:, :, 0]
    return out


def orders(p, steps):
    z = transform(p)
    err = float(np.abs(transform(z, True) - p).max())
    assert err <= 1e-10
    for i in range(8):
        late = np.arange(64) < steps[:, i, None]
        related = z[:, (np.arange(256) & (1 << i)) != 0, :]
        assert not (related * late[:, None]).any()
    contributions = np.stack([z[:, size == n].sum(1) for n in range(9)], axis=1)
    raw = contributions.cumsum(1)
    np.testing.assert_allclose(raw[:, -1], p[:, -1], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        raw[:, 1], p[:, 1 << np.arange(8)].sum(1) - 7 * p[:, 0], atol=1e-12, rtol=0
    )
    return raw, err


def prepare():
    with np.load(replay.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == replay.score.SOURCE
        p, t = f["p"], f["steps"]
    assert p.shape == (192, 256, 64) and t.shape == (192, 8)
    raw, err = orders(p, t)
    means = np.stack([p[:, size == n].mean(1) for n in range(9)], axis=1)
    return {
        "run": 1061,
        "source": b.decoder.sha256_file(replay.PATH),
        "reconstruction": err,
        "raw": raw.tolist(),
        "means": means.tolist(),
    }


def compare(d, paired):
    if paired:
        idx = (
            np.arange(2)[None, :, None, None],
            np.arange(4)[None, None, :, None],
            np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
        )
        v = pairs.describe(d, np.ones_like(d, bool), idx)
    else:
        avg = d.mean(-1).reshape(4, 16)
        samples = np.concatenate([avg[idx].mean((1, 2)) for idx in mixed.draws(16)])
        v = {
            "gain": float(d.mean()),
            "families": avg.mean(1).tolist(),
            "bounds": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return v | {
        "pass": v["gain"] >= 0.0005 and min(v["families"]) > 0 and v["bounds"][0] > 0
    }


def evaluate(doc, inputs):
    previous = json.loads(
        (replay.root / "rtm-autoresearch-1058-mixture.json").read_bytes()
    )
    assert previous["source"] == limit.SOURCE
    raw, means = [np.asarray(doc[k]) for k in ("raw", "means")]
    panels = {}
    for k, (_, y, _) in inputs.items():
        paired = k == "pairs"

        def arrange(x, paired=paired):
            if paired:
                return x[:128].reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
            return x[128:].reshape(4, 2, 8, 64)

        errors = np.stack([(arrange(means[:, n]) - y).ravel() for n in range(9)])
        ref = previous["panels"][k]["brier"]
        w, loss, gap, iterations = limit.solve(errors)
        upper = ref - loss + gap + 1e-12
        full = errors[-1].reshape(y.shape) ** 2
        contrasts = {}
        for n in range(8):
            values = arrange(raw[:, n])
            sq = (values.clip(0, 1) - y) ** 2
            contrasts[str(n)] = compare(sq - full, paired) | {
                "brier": float(sq.mean()),
                "clipped": int(((values > 1) | (values < 0)).sum()),
            }
        panels[k] = {
            "full": float(full.mean()),
            "contrasts": contrasts,
            "dropout": {
                "ref": ref,
                "weights": w.tolist(),
                "loss": loss,
                "gap": gap,
                "gainUpper": upper,
                "steps": iterations,
                "below": upper < 0.0005,
            },
        }
    return {
        "run": 1061,
        "newTargets": 0,
        "heldTargets": 12288,
        "forecasts": replay.digest(doc),
        "reconstruction": doc["reconstruction"],
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(replay.digest(doc), doc["reconstruction"])
    else:
        doc = b.fresh.read(PATH)
        assert doc == prepare()
        b.decoder.print_report(evaluate(doc, replay.score.controls()))
