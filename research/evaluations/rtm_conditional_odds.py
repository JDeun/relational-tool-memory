"""R989. Freeze direct conditional odds before scoring."""

import numpy as np
import rtm_aligned_score as aligned
import rtm_conditional_odds_fit as update
import torch

base = aligned.direct.full.score.base
b, trial = aligned.b, aligned.trial
PATH = aligned.controls.root / "rtm-autoresearch-989-predictions.json.gz"


def predictions(data):
    assert trial.digest(data) == aligned.INPUT
    prev, now = update.fit.inputs(data["sets"][4:], "cpu")
    x = torch.tensor([r["x"] for r in data["sets"][4:]], dtype=torch.float64).reshape(
        -1, 3, 2
    )
    audit, preds = {}, {}
    for name, fn, common in [
        ("outcomeLinear", base.linear, False),
        ("outcomeShared", base.bilinear, True),
        ("outcomeBilinear", base.bilinear, False),
    ]:
        w, loss = update.train(data, fn, "cpu", common)
        assert w.norm() > 0

        def read(a, c, m, fn=fn, common=common):
            return update.predict(fn, a, c, m, common)

        approx, s = read(prev, now, w)
        assert not s[::64].any()
        for a, m in [(now, w), (prev, torch.zeros_like(w))]:
            p, t = read(a, now, m)
            assert not t.any()
            torch.testing.assert_close(
                update.forecast(x, t), x[..., 1].sum(-1), rtol=0, atol=1e-12
            )
        for i in (1, 2):
            p, t = read(prev.roll(i, 1), now.roll(i, 1), w)
            torch.testing.assert_close(s.roll(i, 1), t, rtol=0, atol=1e-12)
            torch.testing.assert_close(approx, p, rtol=0, atol=1e-12)
        out = update.forecast(x, s)
        torch.testing.assert_close(out, approx, atol=1e-7, rtol=0)
        assert 0 <= out.min() <= out.max() <= 1 and np.isfinite(loss).all()
        audit[name] = {
            "matrix": w.tolist(),
            "loss": loss,
            "maxAbs": float(s.abs().max()),
        }
        preds[name] = out.reshape(3, 128, 64).tolist()
    return {
        "run": 989,
        "inputs": aligned.INPUT,
        "training": audit,
        "predictions": preds,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = predictions(b.fresh.read(aligned.controls.bundle))
    b.fresh.write(PATH, doc)
    print(trial.digest(doc))
