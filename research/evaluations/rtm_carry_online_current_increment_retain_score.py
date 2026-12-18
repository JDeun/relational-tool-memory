"""R3138–3140. Test sustained internal responses and matched, removed and refit controls."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_retain as fit
import torch

trial, frozen = fit.trial, fit.frozen
SOURCE = fit.source.TABLE.with_name("rtm-autoresearch-3137-retain.json")
NAMES = (*fit.READERS, *(n + "-off" for n in frozen.CANDIDATES), "start")


def predict(x, z, theta, p, base):
    coeff = np.einsum("hpmk,mkj->hpmj", z, theta)
    off = np.broadcast_to(theta[:4, 0, :], (*z.shape[:2], 4, 10))
    all_coeff = np.concatenate([coeff, off, np.zeros_like(off[:, :, :1])], axis=2)
    u = np.einsum("hpmj,hptj->mhpt", all_coeff, x).clip(0, 1)
    return p + u * (base - p)


def compare(rows):
    out = {}
    for n in frozen.CANDIDATES:
        other = (
            "start",
            "common",
            n + "-off",
            n + "-fast",
            "direct",
            "mixed",
            "mlp6",
            "mlp64",
        )
        wins = {}
        for k in other:
            wins[k] = sum(
                v[n] > v[k]
                for tag, v in rows.items()
                if tag.endswith(("/all", "/matchedReturn"))
            )
        losses = [
            k for k, v in rows.items() if k.endswith("/all") and v[n] < v["start"]
        ]
        failures = [k for k, v in rows.items() if not k.endswith("/all") and v[n] < 0]
        out[n] = {"wins": wins, "losses": losses, "failures": failures}
    return out


def report(lock, old):
    assert trial.seal.sha(SOURCE) == lock
    model = json.loads(SOURCE.read_text())
    assert tuple(model["readers"]) == fit.READERS
    theta = np.array(model["theta"])
    prior, doc, y, masks, steps, flips = fit.train.b.delay.load(old)
    d, j, _, _, live, u, idx = frozen.evidence.load()
    _, raw, local = frozen.readouts(u, doc["locks"])
    h, path = np.indices(flips.shape)
    rows = {}
    checks = []
    for t, schedule in enumerate(frozen.SCHEDULES):
        stop = doc["stop"][t]
        choice = j[h, path, stop]
        np.testing.assert_array_equal(choice, doc["choices"][t])
        neutral = idx[h, path, stop, 1]
        assert not u[neutral][..., 1, 4].any()
        z = fit.signal(raw[neutral], local[neutral])
        base = d["base"]
        x, on = fit.design(steps, stop, flips, choice, base, d["verified"])
        np.testing.assert_array_equal(on, live[h, path, stop])
        p = doc["forecast"][t, trial.NAMES.index("noExtra")]
        pred = predict(x, z, theta, p, base)
        assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
        assert not (pred - p)[:, ~on].any()
        np.testing.assert_array_equal(pred[-1], p)
        n, err = fit.train.b.delay.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert n > 0 and err < 1e-10
        checks.append([n, err])
        delta = (base - y[:, None, :]) ** 2 - (pred - y[:, None, :]) ** 2
        gain = np.einsum("mhpt,p->mht", delta, trial.W)
        for i, env in enumerate(("usual", "shifted")):
            s = slice(i * 128, (i + 1) * 128)
            for phase, mask in masks.items():
                tag = f"{env}/{schedule}/{phase}"
                row = dict(
                    zip(NAMES, gain[:, s][:, mask[s]].mean(1).tolist(), strict=True)
                )
                assert (
                    abs(row["start"] - prior["rows"][tag]["noExtra"]["total"]) < 1e-12
                )
                rows[tag] = row
    return {
        "run": 3140,
        "source": lock,
        "prior": old,
        "rows": rows,
        "prefix": checks,
        "decisions": compare(rows),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
