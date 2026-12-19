"""R1065. Exactness through order three with 14 affine planes over eight reply slots."""

import argparse

import numpy as np
import rtm_recheck_curve_score as previous
import torch

direct = previous.direct
curve, b, root = direct.curve, direct.b, direct.root
PATH = root / "rtm-autoresearch-1065-forecasts.json.gz"


def design():
    blocks = np.array(
        [
            sum(1 << x for x in range(8) if (a & x).bit_count() % 2 == b)
            for a in range(1, 8)
            for b in range(2)
        ]
    )
    assert len(set(blocks)) == 14 and (curve.size[blocks] == 4).all()
    four = np.flatnonzero(curve.size == 4)
    assert len(four) == 70
    for n, count in enumerate((14, 7, 3, 1)):
        for u in np.flatnonzero(curve.size == n):
            assert ((blocks & u) == u).sum() == count
            assert ((four & u) == u).sum() == 5 * count
    return blocks


def verify(p, times, blocks):
    z = curve.orders.transform(p)
    four = np.flatnonzero(curve.size == 4)
    approx = p[:, blocks].mean(1)
    exact = p[:, four].mean(1)
    high = z[:, blocks].mean(1) - z[:, four].mean(1)
    err = float(np.abs(approx - exact - high).max())
    assert err < 1e-10
    eligible = np.flatnonzero(np.isin(curve.size, [0, 2, 6, 8]))
    ids = np.r_[eligible, blocks]
    assert len(ids) == 72
    visible = ((np.arange(64) >= times[..., None]) * (1 << np.arange(8))[:, None]).sum(
        1
    )
    for mask in ids:
        now = np.take_along_axis(p, (visible & mask)[:, None, :], axis=1)[:, 0]
        np.testing.assert_array_equal(now, p[:, mask])
    vals = np.stack(
        [
            p[:, blocks if n == 4 else np.flatnonzero(curve.size == n)].mean(1)
            for n in (0, 2, 4, 6, 8)
        ],
        -1,
    )
    same = np.ptp(p[:, ids], axis=1) == 0
    vals[same] = p[:, 0][same, None]
    return curve.encode(vals), {
        "maxIdentityError": err,
        "meanInputChange": float(abs(approx - exact).mean()),
        "maxInputChange": float(abs(approx - exact).max()),
    }


def prepare():
    doc = b.fresh.read(curve.PATH)
    assert curve.digest(doc) == previous.train.DIGEST
    old = b.fresh.read(direct.PATH)
    assert curve.digest(old) == previous.FROZEN
    blocks = design()
    checks = {}
    for name, path, sha in (
        ("train", curve.RAW, doc["raw"]),
        ("held", curve.replay.PATH, curve.EVAL),
    ):
        assert b.decoder.sha256_file(path) == sha
        with np.load(path, allow_pickle=False) as f:
            x, checks[name] = verify(f["p"], f["steps"], blocks)
        if name == "held":
            x[:128] = (
                x[:128]
                .reshape(2, 2, 4, 8, 64, 16)
                .transpose(0, 2, 3, 1, 4, 5)
                .reshape(128, 64, 16)
                .copy()
            )
        full = np.asarray(doc[name]["x"])
        keep = np.setdiff1d(np.arange(16), [4, 5, 10, 11])
        np.testing.assert_allclose(x[..., keep], full[..., keep], atol=1e-12, rtol=0)
    w = torch.tensor(old["outputs"]["curve_bilinear"]["matrix"], dtype=torch.float32)
    m, d, _ = direct.fit.inputs(x, "cpu")
    s = direct.model.bilinear(m, d, w).sigmoid() - 0.5
    assert not s[::64].any()
    preds = direct.predict(x, s.numpy())
    return {
        "run": 1065,
        "reference": previous.FROZEN,
        "blocks": blocks.tolist(),
        "checks": checks,
        "predictions": {k: v.tolist() for k, v in preds.items()},
    }


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    old = b.fresh.read(direct.PATH)["outputs"]["curve_bilinear"]
    panels = {}
    for k, (_, y, _) in previous.score.controls().items():
        p = np.array(doc["predictions"][k])
        q = np.array(old[k])
        delta = abs(p - q)
        inc = (p - y) ** 2 - (q - y) ** 2
        panels[k] = {
            "mae": float(delta.mean()),
            "max": float(delta.max()),
            "increase": float(inc.mean()),
            "pass": bool(
                delta.mean() <= 0.0001
                and delta.max() <= 0.005
                and inc.mean() <= 0.00005
            ),
        }
    return {
        "run": 1065,
        "forecasts": curve.digest(doc),
        "heldTargets": 12288,
        "newTargets": 0,
        "checks": doc["checks"],
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(curve.digest(doc))
    else:
        b.decoder.print_report(report())
