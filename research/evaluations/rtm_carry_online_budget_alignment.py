"""R3505–3512. Time-align external cause estimates without extra reader calls."""

import json

import numpy as np
import rtm_carry_online_budget_attenuation as old
import torch

seal = old.seal
SOURCES = (
    (3076, "49b05a16e0061ef2a40f4d7ad2bdaeb0d1de2cb34fd28384c931ea335716a861"),
    (3236, "06a8371d0e63eff7e41eb60a7b3718e47ddfb0449bee0b2cdd94d7f206dee289"),
    (3446, "ccf60ba9f57fa6331bf4307cf9011dc502237bc274cbed23340aba95b1e8b7ab"),
)
SOURCE = seal.SEAL.with_name("rtm-autoresearch-3504-attenuation.json")
RULES = (
    "original",
    "fixedFault",
    "fixedChange",
    "readerFault",
    "readerChange",
    "currentFault",
    "currentChange",
)
METHODS = ("internal", "direct")


def scales(source, expected, when):
    n, lock = source
    path = seal.SEAL.with_name(f"rtm-autoresearch-{n}-pool-inputs.npz")
    assert seal.sha(path) == lock
    with np.load(path) as d:
        state, steps = d["state"], d["steps"]
        count, error = seal.frozen.old.panel.prefix.audit(state, steps, d["flips"])
    assert count > 0 and error < 1e-10 and state.min() >= 0 and state.max() <= 1
    np.testing.assert_array_equal(steps[:, 6], when)
    request = steps[:, 5]
    start = request + 2
    time = np.arange(64)

    def at(clock):
        return np.take_along_axis(state, clock[:, None, :, None], axis=2)

    base = at(request[:, None])
    np.testing.assert_allclose(
        base[:, :, 0, :][..., [1, 2, 0]], expected[0], atol=1e-12, rtol=0
    )
    # Before arrival use only the request snapshot (the two forecasts agree).
    clock = np.where(
        time < start[:, None],
        request[:, None],
        np.where(
            time < when[:, None], start[:, None], np.maximum(start, when)[:, None]
        ),
    )
    assert ((clock <= time) | (time < request[:, None])).all()
    snapshots = at(clock)
    values = [np.ones((256, 9, 64))]
    for x in (np.broadcast_to(base, state.shape), snapshots, state):
        values.extend([1 - x[..., 2], 1 - x[..., 1]])
    return np.stack(values), start, float(error)


def effects(p, q, y, first, last, when, scale):
    delta = q - p
    seen = np.arange(64) >= when[:, None, None]
    target = y[:, None]
    rates = np.where(seen, last[:, :2, :, :, None], first[:, :2, :, :, None])
    linear = 2 * delta * (target - p) * rates.mean(0)
    quad = delta**2 * (rates**2).mean(0)
    gains = scale[:, None] * linear - scale[:, None] ** 2 * quad
    for r, factor in enumerate(scale):
        actual = np.mean(
            [
                (p - target) ** 2 - (p + alpha * factor * delta - target) ** 2
                for alpha in rates
            ],
            0,
        )
        np.testing.assert_allclose(gains[r], actual, rtol=0, atol=1e-15)
    return gains


def report():
    assert (
        seal.sha(SOURCE)
        == "bdc71dab08ec055a2dbe2dd604a592c260d38ff797dc95e6d976685c756a76d8"
    )
    ref = json.loads(SOURCE.read_text())["trials"]
    trials = {}
    errors = []
    for source, panel, meta in zip(
        SOURCES, old.prior.panels(), old.metadata(), strict=True
    ):
        n, p, q, w, y, when, first, last, _ = panel
        label, cause, masks = meta
        assert n == label
        scale, start, prefix = scales(source, cause, when)
        assert not np.where(np.arange(64) < start[:, None, None], q - p, 0).any()
        rows = {}
        omit = []
        for t, s in enumerate(seal.SCHEDULES):
            g = effects(p[t], q[t], y, first[:, :, t], last[:, :, t], when, scale)
            values = np.einsum("rmhpt,hp->rmht", g, w[t])
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                for part, flag in masks.items():
                    tag = f"{env}/{s}/{part}"
                    row = values[:, :, sl][:, :, flag[sl]].mean(-1)
                    errors.extend(
                        abs(row[:3] - np.array(ref[str(n)]["rows"][tag])[:, :2]).ravel()
                    )
                    rows[tag] = row
            if n == 3456:
                with np.load(old.prior.reader.PATH) as f:
                    weight = old.reweight(f["grid"][t, ..., 5, 0], w[t])
                omit.append(np.einsum("rmhpt,hp->rm", g, weight) / (256 * 64))
        overall = np.stack([v for k, v in rows.items() if k.endswith("/all")])
        safe = np.stack([v for k, v in rows.items() if not k.endswith("/all")])
        record = {
            "mean": overall.mean(0).tolist(),
            "losses": (safe < 0).sum(0).tolist(),
            "prefixMax": prefix,
            "wins": (overall[:, :, 0] > overall[:, :1, 0]).sum(0).tolist(),
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
        if omit:
            v = np.mean(omit, 0)
            np.testing.assert_allclose(
                v[:3], np.array(ref[str(n)]["omitted"])[:, :2], atol=1e-15, rtol=0
            )
            record["omitted"] = v.tolist()
        trials[n] = record
    assert len(errors) == 432 and max(errors) < 1e-15
    avg = np.array([v["mean"] for v in trials.values()])
    loss = np.array([v["losses"] for v in trials.values()])
    omitted = np.array(trials[3456]["omitted"])
    decision = {}
    for i in (3, 5):
        ok = (
            avg[:, i, 0]
            > np.maximum.reduce(
                (avg[:, 0, 0], avg[:, 1, 0], avg[:, i + 1, 0], avg[:, i, 1])
            )
        ) & (loss[:, i, 0] <= loss[:, 0, 0])
        decision[RULES[i]] = bool(ok.all() and omitted[i, 0] > omitted[0, 0])
    return {
        "run": 3512,
        "rules": RULES,
        "methods": METHODS,
        "source": seal.sha(SOURCE),
        "inputs": SOURCES,
        "trials": trials,
        "maxError": float(max(errors)),
        "pass": decision,
        "forecast": [
            int((avg[:, 5, 0] > avg[:, 1, 0]).sum()) >= 2,
            not bool((avg[:, 5, 0] > np.maximum(avg[:, 0, 0], avg[:, 6, 0])).all()),
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
