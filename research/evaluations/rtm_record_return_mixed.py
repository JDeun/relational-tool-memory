"""R1023. Include never-changed histories during training, keeping the clock fixed."""

import argparse
import json

import numpy as np
import rtm_record_project as teacher
import rtm_record_return_transfer_score as transfer
import torch

study, b, digest = transfer.study, transfer.b, transfer.digest
cal, audit = study.cal, study.audit
root = cal.root
PATH = root / "rtm-autoresearch-1023-forecasts.json.gz"


def training():
    doc, old = cal.task.load()
    y, h = cal.training(old)
    _, phase, key = teacher.pairing()
    truth = torch.tensor(phase.reshape(128, 64) >= 3, dtype=torch.float64)
    assert key == old["trainSource"] and not truth[64:].any()
    assert torch.equal(truth[:64], y)
    train = 2 * np.array(doc["train"]["x"])[..., 14:].sum(-1)
    assert train.shape == truth.shape
    return torch.tensor(train), truth, h


def predict(r, h, weights, kind):
    x = cal.features(torch.as_tensor(r), h, kind)
    return (x @ weights).sigmoid().numpy()


def source():
    row = b.fresh.read(study.PATH)
    assert digest(row) == transfer.FORECAST
    return row


def prepare():
    row = source()
    train, y, h = training()
    locked = b.fresh.read(cal.PATH)
    assert digest(locked) == study.CALIBRATION
    assert h.tolist() == locked["h"]
    r = np.array(row["forecasts"]["original"])
    v = np.array(row["outcome"]["apply"])
    delta = np.array(row["outcome"]["bilinear"]) - v
    records = {}
    for kind in ("calibrated", "time", "evidence"):
        old = torch.tensor(locked["outputs"][kind]["coef"], dtype=torch.float64)
        np.testing.assert_allclose(
            predict(r, h, old, kind), row["forecasts"][kind], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            v + (1 - predict(r, h, old, kind)) * delta,
            row["outcome"][kind],
            rtol=0,
            atol=1e-12,
        )
        w, loss = cal.fit(train, y, h, kind)
        p = predict(r, h, w, kind)
        records["mixed_" + kind] = {
            "coef": w.tolist(),
            "loss": loss,
            "r": p.tolist(),
            "p": (v + (1 - p) * delta).tolist(),
        }
    return {
        "run": 1023,
        "train": cal.task.DIGEST,
        "source": transfer.FORECAST,
        "outputs": records,
    }


def targets():
    doc, _, key = audit.verified()
    receipt = json.loads((root / "rtm-autoresearch-1017-transfer.json").read_bytes())
    assert receipt["source"] == key and receipt["forecasts"] == transfer.FORECAST
    labels, phases, ids = [], [], []
    for v in audit.versions:
        entry = doc["entries"][str(v)]
        path = audit.target(v)
        assert receipt["outcomes"][str(v)] == b.decoder.sha256_file(path)
        y, phase, batch = audit.decode(v, entry, b.fresh.read(path), key)
        labels.append(y[entry["matched"]])
        phases.append(phase[entry["matched"]])
        ids.extend(batch)
    assert (
        len(ids) == len(set(ids)) == 8192
        and digest(sorted(ids)) == source()["attempts"]
    )
    y, phase = [np.asarray(z).reshape(4, 2, 8, 64) for z in (labels, phases)]
    assert not phase[:, 1].any() and (phase[:, 0] >= 3).any(-1).all()
    return y, phase


def interval(d):
    means = d.mean(-1)
    assert means.shape == (4, 2, 8)
    rng = np.random.default_rng(102301)
    sample = means[
        np.arange(4)[None, :, None, None],
        np.arange(2)[None, None, :, None],
        rng.integers(8, size=(50000, 4, 2, 8)),
    ]
    return np.quantile(sample.mean((1, 2, 3)), [0.025, 0.975]).tolist()


def identify(r, phase, key):
    truth = phase >= 3
    errors = {k: (v - truth) ** 2 for k, v in r.items()}
    stats = {
        k: {
            "brier": float(e.mean()),
            "dynamic": float(e[:, 0].mean()),
            "stable": float(e[:, 1].mean()),
            "false": int((r[k][:, 1] > 0.5).sum()),
            "late": float(r[k][:, 1, :, -16:].mean()),
        }
        for k, e in errors.items()
    }
    bounds = {k: interval(errors[k] - errors[key]) for k in ("original", "calibrated")}
    t = truth[:, 0].mean((0, 1))
    oracle = float((t * (1 - t)).mean())
    passed = (
        all(stats[key]["brier"] < s["brier"] for k, s in stats.items() if k != key)
        and all(lo > 0 for lo, _ in bounds.values())
        and stats[key]["false"] < 605 / 2
        and stats[key]["dynamic"] <= oracle
    )
    return {"metrics": stats, "bounds": bounds, "oracle": oracle, "pass": bool(passed)}


def outcome(p, y, phase, key):
    losses = {k: (v - y) ** 2 for k, v in p.items()}

    def compare(d, mask):
        total = (d * mask).sum(-1).reshape(4, 16)
        n = mask.sum(-1).reshape(4, 16)
        assert n.sum() > 0
        vals = []
        for idx in transfer.draws(16):
            den = n[idx].sum((1, 2))
            vals.append(
                np.divide(
                    total[idx].sum((1, 2)), den, out=np.full(500, -1.0), where=den > 0
                )
            )
        return {
            "gain": float(total.sum() / n.sum()),
            "bounds": np.quantile(np.concatenate(vals), [0.025, 0.975]).tolist(),
            "families": (total.sum(1) / np.maximum(n.sum(1), 1)).tolist(),
        }

    vs = {
        k: compare(v - losses[key], np.ones_like(y, bool))
        for k, v in losses.items()
        if k != key
    }
    d = losses["apply"] - losses[key]
    by = {k: compare(d, phase == i) for i, k in enumerate(audit.check.phases.NAMES)}
    passed = (
        all(
            z["gain"] >= 0.0005 and z["bounds"][0] > 0 and min(z["families"]) > 0
            for z in vs.values()
        )
        and d.mean((0, 2, 3)).min() >= 0
        and by["changedRule"]["bounds"][0] > 0
        and all(
            by[k]["gain"] >= 0
            for k in ("inspectionFault", "returnedRule", "returnedInspection")
        )
    )
    return {
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "vs": vs,
        "phases": by,
        "byEnvironment": d.mean((0, 2, 3)).tolist(),
        "pass": bool(passed),
    }


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    row = source()
    r = {k: np.array(v) for k, v in row["forecasts"].items()}
    p = {k: np.array(v) for k, v in row["outcome"].items()}
    for k, v in doc["outputs"].items():
        r[k], p[k] = np.array(v["r"]), np.array(v["p"])
    y, phase = targets()
    name = "mixed_calibrated"
    scores = outcome(p, y, phase, name)
    reference = json.loads((root / "rtm-autoresearch-1017-transfer.json").read_bytes())
    assert all(scores["brier"][k] == v for k, v in reference["brier"].items())
    return {
        "run": 1023,
        "forecasts": digest(doc),
        "heldTargets": 4096,
        "newTargets": 0,
        "identification": identify(r, phase, name),
        **scores,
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
