"""R1540. Paired evaluation of Qwen writes against the existing and new direct arms."""

import argparse

import numpy as np
import rtm_age_audit_contrast_score as contrasts
import rtm_age_audit_write as study
import torch

r = contrasts.r
seal = study.seal
score = r.prior


def read(path, lock):
    assert seal.sha(path) == lock
    return study.data.b.fresh.read(path)


def verify(doc, items, saved, *, expected_run=1539):
    assert doc["run"] == expected_run and doc["ordinary"] == 0
    assert (
        doc["source"] == saved["source"]
        and doc["targetDigest"] == saved["targetDigest"]
    )
    assert doc["training"] == saved["training"]
    assert doc["revision"] == study.local.qwen.checkpoint.REVISION
    assert doc["model"] == study.local.qwen.checkpoint.MODEL
    _, pair, base, _ = seal.inputs()
    held = study.encode(*pair)
    neutral = study.encode(pair[0], pair[0])
    order = np.random.default_rng(153901)
    assert doc["order"] == seal.digest(
        np.stack([order.permutation(12288) for _ in range(2)]).reshape(-1, 128).tolist()
    )
    assert set(doc["weights"]) == set(study.TRAIN)
    for values in doc["weights"].values():
        w = np.asarray(values["matrix"])
        assert w.shape == (8, 8) and np.isfinite(w).all()
        trace = np.asarray(values["trace"])
        assert trace.shape == (192, 3) and np.isfinite(trace).all()
        assert (trace[:, 1:].max(0) > 0).all()
    assert (
        doc["signals"].keys()
        == doc["predictions"].keys()
        == set(study.TRAIN + study.ABLATE)
    )
    for key, signal in doc["signals"].items():
        s = torch.tensor(signal, dtype=torch.float64)
        assert s.shape == (8192,) and s.isfinite().all()
        if key in study.DIRECT:
            w = torch.tensor(doc["weights"][key]["matrix"])
            _, replay = study.predict(None, held, None, w, key)
            torch.testing.assert_close(s, replay.double(), rtol=0, atol=1e-7)
        p = study.combine(held[2], s).reshape(128, 64).numpy()
        np.testing.assert_allclose(
            seal.forecasts.expand(items, p), doc["predictions"][key], rtol=0, atol=1e-12
        )
    proof = doc["hooks"]
    ids = np.asarray(proof["sites"])
    np.testing.assert_array_equal(ids // 64, np.arange(128))
    np.testing.assert_allclose(
        np.asarray(doc["signals"]["internal"])[ids],
        proof["fullSignal"],
        rtol=0,
        atol=1e-5,
    )
    assert seal.digest(neutral[2].tolist()) == proof["withdrawnBase"]
    signal = torch.tensor(proof["withdrawnDifference"], dtype=torch.float64)
    np.testing.assert_allclose(
        study.combine(neutral[2], signal),
        proof["withdrawnPrediction"],
        rtol=0,
        atol=1e-12,
    )
    pre = (
        np.arange(64)[None, :]
        < np.asarray([e["step"] for row in items for e in row["choices"]])[:, None]
    ).ravel()
    np.testing.assert_allclose(
        signal[pre], np.asarray(doc["signals"]["internal"])[pre], rtol=0, atol=1e-6
    )
    errors = proof["errors"]
    assert max(errors["full"], errors["zero"]) <= 1e-5
    assert max(errors[n] for n in ("first", "revokeFull", "restore", "removed")) <= 1e-6
    return seal.forecasts.expand(items, base[1])


def panel(items, labels, prior, new, models, disabled, counts, sl, *, original=None):
    entries = items[sl]
    valid = np.array([e["matched"] for e in entries], bool)

    def take(x):
        return x[valid].reshape(4, 2, 8, 64)

    targets, steps = [take(np.stack(v)) for v in zip(*labels[sl], strict=True)]
    shared = {
        k: np.asarray([e["predictions"][k] for e in entries])
        for k in entries[0]["predictions"]
    }
    assert len(shared) == 33
    for data in prior:
        extra = {
            k: np.asarray(v)[sl]
            for k, v in data["predictions"].items()
            if not any(k.startswith(m + "_") for m in models)
        }
        assert len(extra) == 15 and not shared.keys() & extra.keys()
        shared.update(extra)
    assert len(shared) == 78
    active = {k: np.asarray(v)[sl] for k, v in new["predictions"].items()}
    for v in active.values():
        np.testing.assert_array_equal(v[~valid], shared["ignore"][~valid])
        assert v.min() >= 0 and v.max() <= 1
    primary = take(active.pop("internal"))
    direct = shared | {"write_" + k: active[k] for k in study.DIRECT}
    controls = (
        direct
        | {k: v for k, v in active.items() if k not in study.DIRECT}
        | {"disabled": disabled[sl]}
    )
    assert len(controls) == 88
    if original is not None:
        for k, v in original["predictions"].items():
            if k in study.DIRECT:
                np.testing.assert_array_equal(np.asarray(v)[sl], active[k])
            else:
                controls["original_" + k] = np.asarray(v)[sl]
        assert len(controls) == 94
    loss = (primary - targets) ** 2
    delta = {k: (take(v) - targets) ** 2 - loss for k, v in controls.items()}
    full = np.ones_like(loss, bool)
    vs = {k: score.old.compare(d, full, counts) for k, d in delta.items()}
    novel = np.asarray([e["data"]["novel"] for e in entries], bool).reshape(4, 32)
    masks = {name: steps == i for i, name in enumerate(score.old.NAMES) if i}
    masks["novel"] = np.broadcast_to(novel[valid].reshape(4, 2, 8, 1), steps.shape)
    masks["stable"] = np.broadcast_to(
        (np.arange(2) == 1)[None, :, None, None], steps.shape
    )
    phases = {
        k: score.old.compare(delta["disabled"], v, counts) for k, v in masks.items()
    }
    return {
        "vs": vs,
        "phases": phases,
        "pass": score.adopted(vs, phases),
        "brier": float(loss.mean()),
        "bestDirect": min(direct, key=lambda k: vs[k]["gain"]),
    }


def run(lock):
    doc = read(study.PATH, lock)
    items, models, ref, saved, labels = score.verify(False)
    prior = (
        saved,
        read(r.PATH, contrasts.c.previous.LOCK),
        read(contrasts.c.PATH, contrasts.LOCK),
    )
    assert all(d["source"] == ref["commitment"] for d in prior)
    disabled = verify(doc, items, saved)
    counts = score.old.draws()
    panels = {
        k: panel(items, labels, prior, doc, models, disabled, counts, sl)
        for k, sl in (("usual", slice(4)), ("shifted", slice(4, 8)))
    }
    return {
        "run": 1540,
        "forecasts": lock,
        "newTargets": 0,
        "source": doc["source"],
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    study.data.b.decoder.print_report(run(parser.parse_args().lock))
