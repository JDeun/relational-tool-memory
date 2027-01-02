"""R805. Predict shared reliability structure from completed tool groups only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_notice_peer_trial as run
import torch

b, trial, peers = run.b, run.trial, run.peers
ROOT = peers.bound.ROOT
PARTITIONS = {
    "pooled": ((0, 1, 2, 3),),
    "01-23": ((0, 1), (2, 3)),
    "02-13": ((0, 2), (1, 3)),
    "03-12": ((0, 3), (1, 2)),
    "independent": ((0,), (1,), (2,), (3,)),
}
PRIOR = np.array([1 / 2, 1 / 12, 1 / 12, 1 / 12, 1 / 4])


def data():
    arc = b.fresh.read(ROOT / "rtm-autoresearch-803-notice-evidence.json.gz")
    with run.fresh_domains():
        run.verify(arc, b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS))
        base = arc["sealed"]["data"]
        labels = []
        for version in run.study.RUNS:
            trial.select_fixture(version)
            for s in base["groups"][str(version)]:
                meta = s["meta"]
                packets = arc["outcomes"][meta["name"]]
                labels.append(
                    [
                        trial.verified_outcome(meta, row, p, arc["seal"], s["split"])
                        for row, p in zip(s["rows"], packets, strict=True)
                    ]
                )
    ref = json.loads((ROOT / "rtm-autoresearch-803-notice.json").read_bytes())
    assert ref["seal"] == arc["seal"]
    return np.asarray(base["traces"]), np.asarray(labels), ref


def hypothesis(early, final, partition):
    answer = np.empty_like(early)
    likelihood = np.ones(final.shape[:2])
    for group in partition:
        keys = list(group)
        state = np.full((len(early), 3), 1 / 3)
        for j in range(final.shape[1]):
            factors = peers.likelihood(early[:, j, keys])
            # Exclude the focal position even when a group contains just one tool.
            others = np.stack([np.delete(factors, k, axis=1).prod(1) for k in range(len(keys))], axis=1)
            prior = state[:, None, None, :]
            agree = peers.agree(peers.mean(prior), peers.mean(others))
            half = np.sqrt(prior)
            influence = np.where(agree[..., None], half, np.sqrt(half))
            answer[:, j, keys] = peers.mean(others * influence)
            updated = state * peers.likelihood(final[:, j, keys]).prod(1)
            evidence = updated.sum(1)
            likelihood[:, j] *= evidence
            state = 7 / 8 * updated / evidence[:, None] + 1 / 24
    return answer, likelihood


def model(early, final):
    parts = {}
    scores = []
    for name, groups in PARTITIONS.items():
        parts[name], score = hypothesis(early, final, groups)
        scores.append(score)
    likelihood = np.stack(scores, axis=-1)
    starts = np.empty_like(likelihood)
    starts[:, 0] = PRIOR
    for j in range(1, final.shape[1]):
        updated = starts[:, j - 1] * likelihood[:, j - 1]
        starts[:, j] = updated / updated.sum(-1, keepdims=True)
    parts["learned"] = sum(starts[..., i, None, None] * parts[k] for i, k in enumerate(PARTITIONS))
    return parts, starts


def audit(x, y, ref, output=None):
    order, swap, u, relative, rates = run.assignments()
    rng = np.random.default_rng(80501)
    indices = np.argsort(rng.random((512, 8, 4)), axis=-1)
    rates["shuffled"] = np.where(np.vstack([indices, indices]) < 2, 0.85, 0.15)
    panel = x[order, swap.astype(int)]
    a, c, d, r = np.moveaxis(panel[..., :8, :], -1, 0)
    last = panel[..., -1, 3]
    label = y[order, :8]
    reports = {}
    for name, rate in rates.items():
        match = (u < rate) ^ swap
        parts, starts = model(np.where(match[..., None], r, 1 - r), np.where(match, last, 1 - last))
        predictions = {
            k: c + run.study.method.trial.cue.update(r, np.where(match[..., None], h, 1 - h)) * (a - c)
            for k, h in parts.items()
        }
        if output:
            np.savez_compressed(output / f"rtm-autoresearch-805-{name}.npz", lastPrior=starts[:, -1], **predictions)
        window = relative == 0 if name in ("drop", "recovery") else np.ones_like(relative, dtype=bool)
        loss = {k: float(((v - label) ** 2)[window].mean()) for k, v in {"ignore": d, **predictions}.items()}
        if name != "shuffled":
            old = ref["scenarios"][name]
            assert abs(old.get("first", old)["brier"]["both"] - loss["pooled"]) < 1e-12
        gain = {k: v - loss["learned"] for k, v in loss.items() if k != "learned"}
        if name == "mixed":
            ok = gain["pooled"] >= 0.001 and gain["ignore"] >= 0.0005
        elif name in ("random", "shuffled"):
            ok = gain["ignore"] >= -0.0005
        else:
            ok = gain["pooled"] >= -0.0005
        reports[name] = {"brier": loss, "gain": gain, "lastPriorMean": starts[:, -1].mean(0).tolist(), "pass": ok}
    return {
        "run": 805,
        "newTargets": 0,
        "source": ref["seal"],
        "order": list(PARTITIONS),
        "prior": PRIOR.tolist(),
        "scenarios": reports,
        "advance": all(v["pass"] for v in reports.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(audit(*data(), args.save))
