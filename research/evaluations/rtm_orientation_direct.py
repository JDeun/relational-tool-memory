"""R992. Lock direct forecasts with one orientation and three cause rotations."""

import rtm_exchange_score as prior
import rtm_orientation_fit as update
import torch

joint = prior.joint
b, trial, base = joint.b, joint.trial, joint.base
PATH = joint.odds.aligned.controls.root / "rtm-autoresearch-992-predictions.json.gz"
NAMES = ("canonicalBilinear", "canonicalLinear", "canonicalCause", "canonicalOutcome")


def predictions(data, *, timing_key=None):
    key = timing_key or joint.odds.aligned.INPUT
    assert data["run"] == (1111 if timing_key else 982) and trial.digest(data) == key
    prev, now = update.fit.inputs(data["sets"][4:], "cpu")
    x = torch.tensor([r["x"] for r in data["sets"][4:]], dtype=torch.float64).reshape(
        -1, 3, 2
    )
    audit, preds = {}, {}
    for name, fn, mode in zip(
        NAMES,
        (base.bilinear, base.linear, base.bilinear, base.bilinear),
        ("both", "both", "cause", "outcome"),
        strict=True,
    ):
        w, loss = update.train(data, fn, "cpu", mode)
        assert w.norm() > 0
        s, u = update.read(fn, prev, now, w)
        assert not s[::64].any()
        p = update.forecast(x, s, u, mode)
        assert 0 <= p.min() <= p.max() <= 1
        t, v = update.read(fn, prev.flip(-1), now.flip(-1), w)
        assert torch.equal(u, -v) and torch.equal(s[u != 0], t[u != 0])
        err = float((p + update.forecast(x.flip(-1), t, v, mode) - 1).abs().max())
        assert err <= 1e-10
        for r, m in [(now, w), (prev, torch.zeros_like(w))]:
            a, c = update.read(fn, r, now, m)
            assert not a.any()
            torch.testing.assert_close(
                update.forecast(x, a, c, mode), x[..., 1].sum(-1), atol=1e-10, rtol=0
            )
        for i in (1, 2):
            a, c = update.read(fn, prev.roll(i, 1), now.roll(i, 1), w)
            torch.testing.assert_close(
                update.forecast(x.roll(i, 1), a, c, mode), p, atol=1e-10, rtol=0
            )
        audit[name] = {"matrix": w.tolist(), "loss": loss, "exchangeError": err}
        preds[name] = p.reshape(3, 128, 64).tolist()
    return {
        "run": 1113 if timing_key else 992,
        "inputs": key,
        "training": audit,
        "predictions": preds,
        "ties": int((u == 0).sum()),
        "flipped": int((u < 0).sum()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = predictions(b.fresh.read(joint.odds.aligned.controls.bundle))
    b.fresh.write(PATH, doc)
    print(trial.digest(doc), doc["ties"], doc["flipped"])
