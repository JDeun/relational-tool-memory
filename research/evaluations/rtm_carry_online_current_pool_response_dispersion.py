"""R2963–2968. Within-request delivery dispersion in archived predictions."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_signed as signed
import torch

prev = signed.prev
METHODS = (
    "ignore",
    *[
        f"{state}/{model}"
        for state in ("noRead", "all", "ridge")
        for model in (signed.NAMES if state == "ridge" else prev.MODELS)
    ],
)
COLUMNS = ("total", "meanError", "variance")


def split(p, y, w):
    """p[history,schedule,path,model,time], one target for each history and time."""
    assert p.ndim == 5 and y.shape == (p.shape[0], p.shape[-1])
    assert w.shape == (p.shape[2],) and (w >= 0).all() and abs(w.sum() - 1) < 1e-14
    avg = np.einsum("hspmt,p->hsmt", p, w)
    center = (avg - y[:, None, None]) ** 2
    var = np.einsum("hspmt,p->hsmt", (p - avg[:, :, None]) ** 2, w)
    total = np.einsum("hspmt,p->hsmt", (p - y[:, None, None, None]) ** 2, w)
    err = float(abs(total - center - var).max())
    assert err < 1e-13
    return np.stack((total, center, var), -1), err


def predictions(row, n, src, prior):
    z = signed.signals(n, row)
    before, ridge, _ = signed.calculate(row, z, np.array(src["fits"][str(n)]["theta"]))
    other = prev.predict(row, np.array(prior["folds"][str(n)]["all"]["theta"]), "all")
    _, b, y, masks, *_ = row[0][1]
    base = np.broadcast_to(b[:, None, :, None, :], before[:, :, :, :1].shape)
    p = np.concatenate((base, before[:, :, :, :6], other, ridge), 3)
    assert p.shape[3] == len(METHODS)
    parts, err = split(p, y, prev.old.W)
    return np.einsum("hsmtc,lht->hslmc", parts, masks), masks.sum(-1), err


def summarize(scores, src, prior):
    num, den, errors = (np.stack(q) for q in zip(*scores, strict=True))
    rows = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prev.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prev.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                count = den[:, r, sl].sum(-1)
                assert count.min() > 0
                a = num[:, sl, t, r].sum(1)
                by = a / count[:, None, None]
                m = a.sum(0) / count.sum()
                assert m.shape == (len(METHODS), 3)
                raw = np.array(prior["rows"][key]["byTrial"])
                ref = np.concatenate(
                    [raw[:, :, 0], raw[:, :, 3], src["rows"][key]["ridgeByTrial"]], 1
                )
                np.testing.assert_allclose(
                    by[:, :1, 0] - by[:, 1:, 0], ref, atol=1e-13, rtol=0
                )
                for j, label in enumerate(METHODS[1:], 1):
                    state, method = label.split("/")
                    assert (
                        abs(
                            m[0, 0] - m[j, 0] - src["rows"][key]["means"][method][state]
                        )
                        < 1e-13
                    )
                rows[key] = {
                    "counts": count.tolist(),
                    "byTrial": by.tolist(),
                    "risks": dict(zip(METHODS, m.tolist(), strict=True)),
                }
    return rows, float(errors.max())


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-2962-signed.json"
    assert prev.fit.model.sha(path) == lock
    src = json.loads(path.read_text())
    path = prev.ROOT / "rtm-autoresearch-2950-reconsider.json"
    assert prev.fit.model.sha(path) == src["source"]
    prior = json.loads(path.read_text())
    data = prev.load()
    scores = [
        predictions(row, n, src, prior)
        for n, row in zip(prev.TRIALS, data, strict=True)
    ]
    rows, err = summarize(scores, src, prior)
    return {
        "run": 2968,
        "source": lock,
        "methods": METHODS,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "weights": prev.old.W.tolist(),
        "maxError": err,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
