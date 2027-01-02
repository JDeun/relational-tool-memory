"""R1653. Transfer frozen sign policies to the R1044 observation schedules."""

import numpy as np
import rtm_age_panel_seal as seal
import rtm_trust_sign_rule as rule
import torch

panel, b = seal.panel, seal.b
PATH = seal.root / "rtm-autoresearch-1653-transfer.npz"
SLOTS = np.asarray(rule.blocks.CUTS) - 1


def read_signals(x, models, items):
    signals = {}
    for m, record in models.items():
        assert record["valid"]
        p = b.fresh.read(seal.raw(1044, m))["predictions"]
        s = np.asarray(p["residual"]).reshape(8, 32, 64)
        np.testing.assert_array_equal(panel.forecast(x, s), record["predictions"])
        signals[m] = s.reshape(256, 64)[:, SLOTS]
    direct = panel.fixed.direct
    doc = b.fresh.read(direct.PATH)
    assert seal.digest(doc) == panel.fixed.FROZEN
    for k, row in doc["outputs"].items():
        fn = direct.model.linear if k == "time_linear" else direct.model.bilinear
        a, c, _ = direct.fit.inputs(x, "cpu", k == "time_reverse")
        w = torch.tensor(row["matrix"], dtype=torch.float32)
        s = (fn(a, c, w).sigmoid() - 0.5).numpy().reshape(8, 32, 64)
        np.testing.assert_allclose(
            panel.forecast(x, s),
            [e["predictions"][k] for e in items],
            atol=1e-7,
            rtol=0,
        )
        signals[k] = s.reshape(256, 64)[:, SLOTS]
    assert len(signals) == 6
    return signals


def trajectories(items, ref):
    h, _ = panel.source.learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    select = panel.source.plan.select
    data = []
    for i, item in enumerate(items):
        with panel.fresh.active(item["version"]):
            entries = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, rows, ledger) in enumerate(entries):
                model = select.state(initial)
                assert len(ledger) == 8 and len(rows) == 64
                args = (
                    (model.fixed + model.waiting).numpy(),
                    model.entry.sum(0)[0].numpy(),
                    [(a.numpy(), c.numpy(), p, r) for a, c, p, r in rows],
                    model.error,
                )
                expected = ref[32 * i + j]
                check = panel.source.age.filter_age(
                    *args[:3], ledger, model.error, h[3:4]
                )[0]
                np.testing.assert_allclose(check, expected, atol=1e-10, rtol=0)
                base = {
                    "joint": expected,
                    "steps": sorted(ledger),
                    "replies": [ledger[k] for k in sorted(ledger)],
                }
                data.append(
                    [rule.blocks.block(args, h[3], base, t) for t in rule.blocks.CUTS]
                )
            assert j == 31
        print(item["version"], len(data), flush=True)
    return data


def prepare():
    items, models, key = seal.load()
    x = np.asarray([e["x"] for e in items])
    ref = (2 * x[..., 8:]).reshape(256, 64, 4, 2)
    signals = read_signals(x, models, items)
    data = trajectories(items, ref)
    out = {}
    for k, z in (("off", 0.0), ("up", 0.1), ("down", -0.1)):
        out[k] = rule.replay(data, ref, np.full((256, 3), z), False)
    np.testing.assert_allclose(out["off"], ref, atol=1e-10, rtol=0)
    out["off"] = ref
    for m, v in signals.items():
        for mode in rule.MODES:
            out[m + "_" + mode] = rule.replay(
                data, ref, rule.action(v, mode), mode == "expire"
            )
    allp = np.stack(list(out.values()))
    assert allp.shape == (33, 256, 64, 4, 2)
    np.testing.assert_allclose(allp.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    assert 0 <= allp.min() <= allp.max() <= 1
    return {
        "commitment": np.array(key),
        "names": np.array(list(out)),
        "predictions": allp,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
    print(b.decoder.sha256_file(PATH))
