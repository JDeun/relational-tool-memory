"""R1109. Discriminative cause prior using the same labels and batches as R1104."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_incidence as study
import torch

prior = study.prior
b, digest = study.b, study.digest
PATH = study.evaluate.replay.archive(1109)
LOCK = "5a2f4dc94de9ec1b62c29038fdf4780997d2a682e65c925c99f8870891af8d26"


def train(data, folder):
    source = study.evaluate.study.source
    assert b.decoder.sha256_file(source.PATH) == source.fit.DIGEST
    _, idx = source.fit.load(source.PATH, "cpu")
    assert idx.unique().numel() == 2048
    training = data["sets"][:4]
    assert [r["version"] for r in training] == [803, 806, 820, 825]
    y = torch.tensor([r["y"] for r in training], dtype=torch.float64).flatten()
    values, logs = zip(
        *(prior.run(row, np.eye(9)) for row in prior.records(folder, 0, 4)), strict=True
    )

    def flat(a):
        return torch.from_numpy(a.transpose(0, 2, 1).reshape(-1, 9))

    score = flat(np.stack(values)[..., 1].sum(-1))
    log = flat(np.stack(logs))
    base = torch.from_numpy(prior.components()[0])
    joint = log + base.log()
    zero = (joint.softmax(-1) * score).sum(-1)
    expected = np.array([r["x"] for r in training]).reshape(-1, 3, 2)[..., 1].sum(-1)
    gap = float(abs(zero.numpy() - expected).max())
    assert gap < 1e-10
    mix = {"legacy": base.tolist()}
    history = {}
    for name, groups in prior.GROUPS.items():
        index = torch.tensor(groups)
        offsets = torch.zeros(max(groups) + 1, requires_grad=True, dtype=torch.float64)
        opt = torch.optim.Adam([offsets], lr=0.01)
        losses = []
        for rows in idx.reshape(64, 32):
            opt.zero_grad(set_to_none=True)
            weights = (joint[rows] + offsets[index]).softmax(-1)
            prediction = (weights * score[rows]).sum(-1)
            loss = (prediction - y[rows]).square().mean()
            loss.backward()
            assert offsets.grad.isfinite().all()
            opt.step()
            losses.append(float(loss.detach()))
        history[name] = losses
        mix[name] = (base.log() + offsets.detach()[index]).softmax(0).tolist()
    assert len({losses[0] for losses in history.values()}) == 1
    return {
        "run": 1109,
        "mixtures": mix,
        "training": 2048,
        "loss": history,
        "maxError": gap,
        "blocks": source.fit.DIGEST,
    }


def prepare(folder):
    data = b.fresh.read(prior.state.aligned.controls.bundle)
    assert digest(data) == prior.state.aligned.INPUT
    return study.infer(folder, train(data, folder), 1109)


def report(folder, key):
    record = b.fresh.read(PATH)
    assert digest(record) == key and record == prepare(folder)
    earlier = b.fresh.read(study.PATH)
    assert digest(earlier) == LOCK
    return study.compare(folder, record, key, earlier=earlier)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true")
    group.add_argument("--digest")
    args = parser.parse_args()
    if args.lock:
        assert not PATH.exists()
        doc = prepare(args.folder)
        b.fresh.write(PATH, doc)
        print(digest(doc), doc["legacyError"])
    else:
        b.decoder.print_report(report(args.folder, args.digest))
