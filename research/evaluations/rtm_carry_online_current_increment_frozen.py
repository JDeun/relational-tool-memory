"""R3082–3083. Frozen five-fit probability averages and target-free prefix checks."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_confirmed_frozen as old
import rtm_carry_online_current_increment_read as read
import rtm_carry_online_current_pool_response_early_refit as refit
import torch

evidence, data, model, fit = read.evidence, read.data, read.model, read.fit
prior, earlier = evidence.previous, read.earlier
first, extra = refit.first, refit.extra
PATH = data.PATH.with_name("rtm-autoresearch-3083-increment-frozen.npz")
BACKBONES = {
    k: PATH.with_name(f"rtm-autoresearch-{i}-response-{suffix}.npz")
    for i, (k, suffix) in enumerate(
        zip(prior.PORTS, ("2b", "olmo", "gemma"), strict=True), 3079
    )
}
SCHEDULES = earlier.SCHEDULES
CANDIDATES = prior.MODELS
OTHERS = ("direct", "mixed", "mlp64")
CONTROLS = ("noExtra", *OTHERS, "linearized")
NAMES = (*CANDIDATES, *(k + "-fast" for k in CANDIDATES), "noExtra", *OTHERS, "none")
LOCK = "59e519e9a9cf4efabca41eeaacef8f37807fc494ffa1e8ce3eece06c78cba94d"
RUNS = (
    "3066-early-refit",
    "3058-early-score",
    "3050-opportunity",
    "3043-return-weight",
    "3037-projection",
    "3030-nested",
    "3022-extra",
    "3015-centered",
    "3007-neutral-cells",
    "3000-neutral",
)
SOURCES = [PATH.with_name(f"rtm-autoresearch-{run}.json") for run in RUNS]


def weights():
    digest = LOCK
    docs = []
    for path in SOURCES:
        assert model.sha(path) == digest
        doc = json.loads(path.read_text())
        docs.append(doc)
        digest = doc["source"]
    return docs[0], docs[4], docs[7], docs[8], docs[9]


def readouts(u, locks):
    with patch.multiple(old, read=read, evidence=evidence, BACKBONES=BACKBONES):
        alarm, signals = old.responses(u, locks)
    with np.load(read.PATH) as f:
        local = np.tanh(f["scores"][:6]).transpose(1, 0, 2)
    raw = np.tanh(np.stack([signals[k] for k in NAMES[:8]], axis=1))
    np.testing.assert_allclose(raw[:, 0], local[:, 0], rtol=0, atol=1e-14)
    return alarm, raw, local


def prepare_features(d, j, s, q, live, idx, stops, raw, local):
    h, p = np.indices(stops.shape[1:])
    b = d["base"]
    with np.load(fit.PATH) as w:
        theta = torch.from_numpy(w["mlp6_theta"])
    parts = []
    for stop in stops:
        pos = h, p, stop
        selected = j[pos]
        wrong = (d["flips"] >> selected) & 1
        columns, f, active = fit.train.features(
            b, d["verified"][h, p, selected], d["steps"][h, stop], stop, wrong
        )
        _, x, _ = fit.base.prior.features(columns, b, f, s[pos], q[pos])
        valid = live[pos]
        assert (valid <= active).all()
        a, c = idx[pos].transpose(2, 0, 1)
        z = local[a, extra.BASE] - local[c, extra.BASE]
        assert not z[wrong == 0].any()
        gate = fit.gate(
            torch.from_numpy(x),
            fit.fixed(),
            torch.from_numpy(z),
            theta,
            torch.from_numpy(valid),
        ).numpy()
        late = fit.prior.prediction(gate, b, f)
        np.testing.assert_array_equal(late[~active], b[~active])
        parts.append((x, local[c], active & ~valid, raw[c], late, selected))
    return tuple(np.stack(v, axis=1) for v in zip(*parts, strict=True))


def fold(n, docs, features, signal, late, b):
    ref, project, parent, src, common = docs
    key = str(n)
    cell = np.asarray(src["fits"][key]["cell"])
    w = np.asarray(common["fits"][key]["weights"]["common"]["theta"])[0]
    initial = np.asarray(parent["fits"][key]["theta"])[extra.BASE]
    x, z, _, _, a, early = extra.stage(features, cell, w, initial)
    reader = ref["fits"][key]
    centered = signal - np.asarray(reader["cell"])[first.prior.cells(x)]
    resid = refit.remove(z[..., extra.BASE, :], centered, reader["projection"])
    coeff = np.einsum("hspmi,mij->hspmj", resid, np.asarray(reader["theta"]))
    add = np.einsum("hspmj,hsptj->hspmt", coeff, x)
    u = np.where(early[:, :, :, None], (a[:, :, :, None] + add).clip(0, 1), 0.0)
    ctrl = project["fits"][key]
    controls = first.apply(
        x, refit.proj.apply(z, ctrl["projection"]), a, early, np.asarray(ctrl["theta"])
    )
    np.testing.assert_array_equal(controls[:, :, :, extra.BASE], a)
    ratios = np.concatenate([u, a[:, :, :, None], controls[:, :, :, [1, 2, 4]]], axis=3)
    p = late[:, :, :, None] + ratios * (b[:, None, :, None] - late[:, :, :, None])
    off = p[:, :, :, 8:9]
    v = off + x[:, :, :, None, :, 15].clip(0, 1) * (p - off)
    assert not np.where(early[:, :, :, None], 0, v - late[:, :, :, None]).any()
    return v


def prepare(locks):
    d, j, s, q, live, u, idx = evidence.load()
    alarm, raw, local = readouts(u, locks)
    rank = evidence.ref.source.data.rank
    rank.audit(alarm[:, :, rank.T], d["flips"])
    stops = earlier.schedule(d["x"], alarm)
    x, z, early, signal, late, selected = prepare_features(
        d, j, s, q, live, idx, stops, raw, local
    )
    blank = np.zeros_like(late)
    features = (x, z, early, blank, blank)
    docs = weights()
    b = d["base"]
    values = [fold(n, docs, features, signal, late, b) for n in refit.prev.TRIALS]
    p = np.mean(values, axis=0)
    p = np.where(early[:, :, :, None], p, late[:, :, :, None])
    none = np.broadcast_to(b[:, None, :, None], p[:, :, :, :1].shape)
    pred = np.concatenate((p, none), axis=3).transpose(1, 3, 0, 2, 4)
    assert pred.shape == (2, 13, 256, 9, 64)
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    errors = []
    for a in pred:
        count, err = prior.prev.score.trial.prefix.audit(
            np.moveaxis(a, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        errors.append([count, err])
    return {
        "locks": np.array(locks),
        "names": np.array(NAMES),
        "schedules": np.array(SCHEDULES),
        "forecast": pred,
        "stop": stops,
        "choices": selected.transpose(1, 0, 2),
        "errors": np.array(errors),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    model.save(PATH, prepare(sys.argv[1:]))
