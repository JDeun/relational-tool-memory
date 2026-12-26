"""R1170–71. Select a threshold using twin-excluded assignment loss, never held labels."""

import argparse

import numpy as np
import rtm_link_internal as internal
import rtm_link_score as score
import torch

study, test = score.study, score.test


def archive(m):
    name = "1170" if not m else "1171-" + m
    return test.root / f"rtm-autoresearch-{name}-choices.json.gz"


def fit_threshold(cost, z, ref):
    train = z[:128]
    values = np.unique(train)
    cuts = np.r_[
        np.nextafter(values[0], -np.inf), (values[:-1] + values[1:]) / 2, values[-1]
    ]
    cuts[1:-1] = np.where(cuts[1:-1] < values[1:], cuts[1:-1], values[:-1])
    bits = (train[None, :] > cuts[:, None]).astype(int)
    assert len(np.unique(bits, axis=0)) == len(cuts)
    loss = torch.cat(
        [cost.loss(x) for x in torch.tensor(bits, dtype=torch.float64).split(32)]
    ).numpy()
    idx = np.flatnonzero(loss <= loss.min() + 1e-12)
    choice = int(idx[(bits[idx] != ref[:128]).sum(1).argmin()])
    return float(cuts[choice]), {
        "candidates": len(cuts),
        "chosen": choice,
        "trainLoss": float(loss[choice]),
    }


def changes(x, z):
    i, j = np.triu_indices(128, 1)
    a, b = np.sign(x[i] - x[j]), np.sign(z[i] - z[j])
    active = a != 0
    return {
        "reversed": int((a * b < 0).sum()),
        "distinct": int(active.sum()),
        "tiesBroken": int(((~active) & (b != 0)).sum()),
        "tiesMade": int((active & (b == 0)).sum()),
    }


def prepare(m=None):
    pre = test.b.fresh.read(study.PATH)
    assert test.digest(pre) == score.LOCK
    doc = study.source()
    train = doc["train"]
    log = np.array(train["log"] + doc["held"]["log"])
    ref = (log > 0).astype(int)
    cost = study.fit.Assignment(train["category"], train["twin"], "cpu")
    history = test.b.fresh.read(study.swap.audit.study.archive(None))
    assert test.digest(history) == pre["plans"]
    table = study.swap.inputs()[0]
    base, info = fit_threshold(cost, log, ref)
    assert base == pre["rows"]["threshold"]["fit"]["cut"]
    if m:
        proof = test.b.fresh.read(internal.raw(m))
        internal.verify(m, doc, proof)
        signals = {m: np.asarray(proof["predictions"]["residual"])}
        key = test.b.decoder.sha256_file(internal.raw(m))
    else:
        signals = {
            name: np.asarray(pre["rows"][name]["fit"]["s"])
            for name in ("linear", "bilinear", "reverse")
        }
        key = score.LOCK
    rows = {}
    for name, s in signals.items():
        z = log + 16 * s
        c, meta = fit_threshold(cost, z, ref)
        for suffix, raw, cut in (
            ("tuned", z, c),
            ("shared", z, base),
            ("removed", log, c),
            ("zero", z, 0.0),
        ):
            flags = (raw > cut).astype(int)
            details = {
                "cut": cut,
                "order": changes(log, raw),
                "changedHeld": int((flags[128:] != (log[128:] > base)).sum()),
            }
            if suffix == "tuned":
                details.update(meta)
            row = study.decode(flags[:128], flags[128:], details, cost, table, history)
            if suffix == "tuned":
                assert abs(row["hardLoss"] - meta["trainLoss"]) < 1e-12
            if m:
                for k in ("removed", "currentOnly", "retracted", "restored"):
                    delta = np.array(proof["predictions"][k])
                    np.testing.assert_array_equal(
                        log + 16 * delta > cut, (z if k == "restored" else log) > cut
                    )
            rows[name + "_" + suffix] = row
    return {
        "run": 1171 if m else 1170,
        "model": m,
        "source": key,
        "base": base,
        "selection": info,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    torch.set_num_threads(1)
    m = parser.parse_args().model
    path = archive(m)
    assert not path.exists()
    doc = prepare(m)
    test.b.fresh.write(path, doc)
    print(m, test.digest(doc))
