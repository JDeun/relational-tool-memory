"""R841. Direct interaction of pre-check context and correction with the same optimizer."""

import json

import numpy as np
import rtm_pair_write_score as score
import torch

source, train, audit = score.source, score.train, score.audit
ROOT, b = source.ROOT, source.b


def direct(memory, delta, matrix):
    p = 2 * memory[:, 16:24]
    base = 2 * memory[:, 25:32:2].sum(1)
    return (base + ((2 * delta @ matrix) * p).sum(-1)).clamp(0, 1)


def ranks(data):
    x = np.asarray([s["x"] for s in data], dtype=np.float64).reshape(-1, 16)
    p, q = 2 * x[:, :8], 2 * x[:, 8:]
    delta = q - p
    design = (delta[:, :, None] * p[:, None, :]).reshape(len(x), 64)
    rank = int(np.linalg.matrix_rank(design))
    simple = int(np.linalg.matrix_rank(delta))
    assert simple <= 7 and rank <= 56
    return {"linear": simple, "bilinear": rank}


def fit(data):
    m, d = train.tensors(data[:4], "cpu")
    y = train.labels(data[:4], "cpu")
    matrix, trajectory = train.train(direct, m, d, y)
    held, change = train.tensors(data[4:], "cpu")
    pred = direct(held, change, matrix)
    prior = direct(held, change * 0, matrix)
    np.testing.assert_array_equal(prior, 2 * held[:, 25:32:2].sum(1))
    return pred.numpy(), matrix.numpy(), trajectory


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    ref = json.loads((ROOT / "rtm-autoresearch-840-training.json").read_bytes())
    pred, matrix, loss = fit(data)
    y = np.array([s["y"] for s in data[4:]]).reshape(-1)
    errors = (pred - y) ** 2
    reports = {}
    for prior in ref["results"]:
        name = prior["model"]
        path = ROOT / f"rtm-autoresearch-840-{name}.json.gz"
        assert b.decoder.sha256_file(path) == prior["sha256"]
        proof = b.fresh.read(path)
        assert proof["inputs"] == score.study.digest(data)
        old = (np.array(proof["predictions"]["internal"]) - y) ** 2
        assert abs(old.mean() - prior["brier"]["internal"]) < 1e-12
        blocks = (errors - old).reshape(4, 4, -1).mean(-1)
        bounds = audit.bootstrap(blocks)
        gain = float(blocks.mean())
        reports[name] = {"internalGain": gain, "bounds": bounds, "pass": gain >= 0.001 and bounds[0] > 0}
    b.decoder.print_report(
        {
            "run": 841,
            "newTargets": 0,
            "rank": ranks(data[:4]),
            "brier": float(errors.mean()),
            "matrix": matrix.tolist(),
            "trainingLoss": loss,
            "models": reports,
        }
    )
