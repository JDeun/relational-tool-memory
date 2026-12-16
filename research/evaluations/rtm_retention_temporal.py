"""R972. Supervise a small temporal correction of cause odds, without target labels."""

import numpy as np
import rtm_retention_split_score as prior
import torch

trial, b, plan = prior.trial, prior.b, prior.trial.plan
path = trial.root / "rtm-autoresearch-972-forecasts.json.gz"


def features(p, history):
    data = [p[..., 1:]]
    for lag in (1, 4, 8):
        x = torch.zeros_like(data[0])
        x[..., lag:, :] = data[0][..., :-lag, :]
        data.append(x if history else data[0])
    return torch.cat([torch.ones_like(p[..., :1]), *data], -1)


def adjust(inputs, w):
    relative = inputs @ w
    return torch.exp(torch.cat((torch.zeros_like(relative[..., :1]), relative), -1))


def fit(mass, labels, history):
    x = features(mass, history).reshape(-1, 9)
    p = mass.reshape(-1, 3)
    y = labels.flatten()
    valid = p.gather(1, y[:, None]).flatten() > 0
    p, x, y = p[valid], x[valid], y[valid]
    assert len(y) > 0
    w = torch.zeros(9, 2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.03)
    trace = []
    for _ in range(256):
        raw = p * adjust(x, w)
        truth = raw.gather(1, y[:, None]).flatten()
        loss = (raw.sum(-1).log() - truth.log()).mean() + 0.001 * w.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
    assert np.isfinite(trace).all() and w.isfinite().all()
    return w.detach(), {
        "loss": trace,
        "matrix": w.detach().tolist(),
        "excluded": int((~valid).sum()),
    }


def predict(joint, w, history):
    x = features(joint.sum(-1), history)
    raw = joint * adjust(x, w)[..., None]
    result = raw / raw.sum((-2, -1), keepdim=True)
    assert torch.isfinite(result).all() and (result >= 0).all()
    return torch.cat([result.sum(-1), result[..., 1].sum(-1, keepdim=True)], -1)


def training():
    run = plan.run
    doc, key = run.published()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    states, labels = [], []
    for i, v in enumerate(run.versions):
        e = doc["entries"][str(v)]
        with run.twins.active(v):
            for j, inputs in enumerate(
                plan.select.initial_states(weights, e, i, [True] * 16, 1)
            ):
                if not e["matched"][j]:
                    continue
                _, joint = plan.lane(*inputs)
                np.testing.assert_allclose(
                    joint[:, :, 1].sum(-1), e["cells"][j]["all"], atol=1e-10, rtol=0
                )
                phase = np.asarray(doc["audit"][str(v)][j]["phase"])
                states.append(joint.sum(-1))
                labels.append(np.where(phase < 3, phase, 0))
        print(v, len(labels), flush=True)
    assert np.shape(labels) == (64, 64)
    return key, torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(labels))


def prepare():
    assert not path.exists()
    source, mass, labels = training()
    entries, key = trial.load()
    proven = b.fresh.read(prior.split.archive)
    assert proven["source"] == key and trial.trial.digest(proven) == prior.DIGEST
    joint = torch.from_numpy(
        np.stack(
            [
                np.asarray(proven["joint"][str(v)])[entries[str(v)]["matched"], 1]
                for v in trial.versions
            ]
        )
    )
    assert joint.shape == (16, 8, 64, 3, 2)
    outputs = {}
    for name, history in (("current", False), ("history", True)):
        w, record = fit(mass, labels, history)
        pred = predict(joint, w, history)
        assert pred.shape == (16, 8, 64, 4)
        for i in range(16):
            if i % 8 >= 4:
                continue
            left, right = [entries[str(trial.versions[k])] for k in (i, i + 4)]
            for j, g in enumerate(np.flatnonzero(left["matched"])):
                cut = int(
                    plan.paths.divergence(left["cells"][g], right["cells"][g]).min()
                )
                assert torch.equal(pred[i, j, :cut], pred[i + 4, j, :cut])
        outputs[name] = record | {"predictions": pred.tolist()}
    item = {
        "run": 972,
        "train": source,
        "evaluation": key,
        "inputs": prior.DIGEST,
        "training": {"mass": mass.tolist(), "labels": labels.tolist()},
        "outputs": outputs,
    }
    b.fresh.write(path, item)
    print(trial.trial.digest(item), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
