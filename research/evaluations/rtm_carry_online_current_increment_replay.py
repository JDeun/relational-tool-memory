"""R3082. Reconstruct each development prediction without using prospective labels."""

import json

import numpy as np
import rtm_carry_online_current_increment_frozen as frozen
import torch

refit = frozen.refit
prev = refit.prev


def verify():
    docs = frozen.weights()
    port = json.loads(frozen.SOURCES[1].read_text())
    baseline = json.loads(frozen.SOURCES[3].read_text())
    signal, _ = refit.port.signals(port["ports"])
    data, features = frozen.first.prior.materials()
    with np.load(prev.read.PATH) as f:
        local = np.tanh(f["scores"][:6]).transpose(1, 0, 2)
        indices = f["index"]
    scores = []
    for i, n in enumerate(prev.TRIALS):
        d, stops, pair, live, q, s = prev.read.load(n)
        j = prev.read.panels.archive.inputs(n)[3]
        idx = indices[i].copy()
        wrong = pair[..., 0, 1, 3] == 1
        idx[..., 0] = np.where(wrong, idx[..., 0], idx[..., 1])
        x, z, early, _, late, selected = frozen.prepare_features(
            d, j, s, q, live, idx, stops, local, local
        )
        h, path = np.indices(stops.shape[1:])
        np.testing.assert_array_equal(
            selected, np.stack([j[h, path, t] for t in stops], 1)
        )
        for a, b in zip((x, z, early), features[i][:3], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)
        original, base, y, masks, *_ = data[i][0][1]
        np.testing.assert_allclose(
            late, original[:, :, :, frozen.extra.BASE], rtol=0, atol=1e-13
        )
        v = frozen.fold(
            n, docs, (x, z, early, late * 0, late * 0), signal[i], late, base
        )
        target = y[:, None, None, None, :]
        gain = (base[:, None, :, None] - target) ** 2 - (v - target) ** 2
        r = np.einsum("hspmt,p->hsmt", gain, prev.old.W)
        scores.append((np.einsum("hsmt,lht->hslm", r, masks)[..., None], masks.sum(-1)))
        print(n, "replayed", v.size, flush=True)
    for key, ref, _, by, _ in frozen.first.study.partial.aggregate(scores, docs[0]):
        np.testing.assert_allclose(
            by[:, :9, 0], np.array(ref["byTrial"])[:, :, 0], atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            by[:, 9:, 0],
            np.array(baseline["rows"][key]["byTrial"])[:, [1, 2, 4], 1],
            atol=1e-13,
            rtol=0,
        )
    print("verified", len(docs[0]["rows"]), "slices", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
