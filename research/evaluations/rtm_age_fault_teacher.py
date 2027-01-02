"""R1095. Use a training-only cause label with a matched opposite-world control."""

import numpy as np
import rtm_age_fault_odds as study
import torch

direct, trial, b, root = study.direct, study.trial, study.b, study.root
digest = study.digest
PATH = root / "rtm-autoresearch-1095-forecasts.json.gz"


def fault(x, s):
    z = direct.fit.masses(torch.tensor(x, dtype=torch.float64))
    p = direct.fit.combine(direct.fit.classify(z), torch.tensor(s, dtype=torch.float64))
    return direct.old.split(p.numpy())


def prepare():
    doc = b.fresh.read(trial.source.PATH)
    audit = b.fresh.read(trial.PATH)
    assert digest(doc) == trial.source.LOCK and digest(audit) == study.score.INPUTS
    _, phase, key = trial.source.source.prior.teacher.pairing()
    assert key == trial.source.previous.earlier()["training"]
    assert phase.shape == (2, 2, 4, 8, 64)
    targets = (phase == 2).astype(int)
    np.testing.assert_array_equal(targets[:, ::-1], phase == 1)
    train = study.encode(doc["train"]["x"])
    held = {
        k: study.encode(v["held"]["x"])
        for k, v in (("original", doc), ("confirmed", audit))
    }
    outputs = {}
    for candidate in (*study.MODES, "opposite"):
        mode = candidate if candidate != "opposite" else "bilinear"
        labels = targets[:, ::-1] if candidate == "opposite" else targets
        rows = direct.hide_fault(train).tolist() if mode == "hidden" else train
        data = {
            "order": doc["order"],
            "train": {"x": rows, "y": labels.reshape(128, 64).tolist()},
        }
        model = (
            direct.old.model.linear if mode == "linear" else direct.old.model.bilinear
        )

        def call(m, d, w, fn=model):
            return fn(m, d, w).sigmoid() - 0.5

        w, loss = direct.fit.fit(data, call, "cpu", mode == "reverse", task=False)
        assert w.isfinite().all() and w.norm() > 0 and np.isfinite(loss).all()
        row = {
            "matrix": w.tolist(),
            "loss": loss,
            "targetDigest": digest(data["train"]["y"]),
        }
        for name, x in held.items():
            s = trial.transfer(x, mode, row["matrix"])
            row[name] = {
                "s": s.tolist(),
                "cause": {k: v.tolist() for k, v in fault(x, s).items()},
                **{k: v.tolist() for k, v in direct.predict(x, s).items()},
            }
        outputs["teacher_" + candidate] = row
    return {
        "run": 1095,
        "source": trial.source.LOCK,
        "confirmed": study.score.INPUTS,
        "teacher": key,
        "faults": int(targets.sum()),
        "training": digest(train),
        "held": {k: digest(v) for k, v in held.items()},
        "outputs": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), doc["faults"])
