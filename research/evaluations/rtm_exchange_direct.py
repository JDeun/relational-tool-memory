"""R990. Freeze exchange-equivariant direct forecasts."""

import rtm_conditional_odds_score as ref
import rtm_exchange_fit as update
import torch

odds = ref.odds
b, trial, base = odds.b, odds.trial, odds.base
PATH = odds.aligned.controls.root / "rtm-autoresearch-990-predictions.json.gz"
NAMES = ("jointBilinear", "jointLinear", "evenOnly", "oddOnly")


def old_error(prev, now, x):
    old = b.fresh.read(odds.aligned.controls.path)
    new = b.fresh.read(odds.PATH)
    assert trial.digest(old) == odds.aligned.PRED and trial.digest(new) == ref.DIGEST
    result = {}
    for name, archive, fn, key in [
        ("cause", old, update.fit.mixture, "bilinear"),
        ("outcome", new, update.odds.forecast, "outcomeBilinear"),
    ]:
        w = torch.tensor(archive["training"][key]["matrix"], dtype=torch.float32)
        values = []
        for a, c, z in [(prev, now, x), (prev.flip(-1), now.flip(-1), x.flip(-1))]:
            m, d = update.fit.rotate(a, c)
            s = base.bilinear(m, d, w).reshape(-1, 3)
            # R982 archived NumPy exp on FP32 logits. Replay that path for its checksum.
            if name == "cause":
                values.append(
                    torch.from_numpy(odds.aligned.direct.forecast(z.numpy(), s.numpy()))
                )
            else:
                values.append(fn(z, s))
        target = torch.tensor(
            archive["predictions"]["alignedBilinear" if name == "cause" else key],
            dtype=torch.float64,
        )
        torch.testing.assert_close(values[0], target.flatten(), atol=1e-12, rtol=0)
        diff = (values[0] + values[1] - 1).abs()
        result[name] = {"max": float(diff.max()), "mean": float(diff.mean())}
    return result


def predictions(data):
    assert trial.digest(data) == odds.aligned.INPUT
    prev, now = update.fit.inputs(data["sets"][4:], "cpu")
    x = torch.tensor([r["x"] for r in data["sets"][4:]], dtype=torch.float64).reshape(
        -1, 3, 2
    )
    old = old_error(prev, now, x)
    audit, preds, disabled = {}, {}, {}
    for name, fn, mode in zip(
        NAMES,
        (base.bilinear, base.linear, base.bilinear, base.bilinear),
        ("both", "both", "cause", "outcome"),
        strict=True,
    ):
        w, loss = update.train(data, fn, "cpu", mode)
        assert w.norm() > 0
        e, o = update.read(fn, prev, now, w)
        assert not e[::64].any() and not o[::64].any()
        p = update.forecast(x, e, o, mode)
        assert 0 <= p.min() <= p.max() <= 1
        a, c = update.read(fn, prev.flip(-1), now.flip(-1), w)
        torch.testing.assert_close(a, e, rtol=0, atol=0)
        torch.testing.assert_close(c, -o, rtol=0, atol=0)
        err = float((p + update.forecast(x.flip(-1), a, c, mode) - 1).abs().max())
        assert err <= 1e-10
        for r, m in [(now, w), (prev, torch.zeros_like(w))]:
            a, c = update.read(fn, r, now, m)
            assert not a.any() and not c.any()
            torch.testing.assert_close(
                update.forecast(x, a, c, mode), x[..., 1].sum(-1), atol=1e-12, rtol=0
            )
        for i in (1, 2):
            a, c = update.read(fn, prev.roll(i, 1), now.roll(i, 1), w)
            torch.testing.assert_close(
                update.forecast(x.roll(i, 1), a, c, mode), p, atol=1e-12, rtol=0
            )
        if name == NAMES[0]:
            for side in ("cause", "outcome"):
                disabled[side] = (
                    update.forecast(x, e, o, side).reshape(3, 128, 64).tolist()
                )
        audit[name] = {"matrix": w.tolist(), "loss": loss, "exchangeError": err}
        preds[name] = p.reshape(3, 128, 64).tolist()
    return {
        "run": 990,
        "inputs": odds.aligned.INPUT,
        "training": audit,
        "predictions": preds,
        "only": disabled,
        "previousErrors": old,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = predictions(b.fresh.read(odds.aligned.controls.bundle))
    b.fresh.write(PATH, doc)
    print(trial.digest(doc), doc["previousErrors"])
