"""R1774. Learn an interaction of two consecutive interventions in the final block."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_consecutive as data
import torch

fit, reader = data.fit, data.reader
LOCK = "88942b7440afb0f3d87fe5fa13b2e0b1b772f039cdbf8858863f506fbdb267ea"
PATH = reader.root / "rtm-autoresearch-1774-consecutive.npz"
TIMES = reader.root / "rtm-autoresearch-1774-times.json"


def inputs():
    assert reader.sha(data.PATH) == LOCK and reader.sha(reader.panel.PATH) == data.HELD
    train = fit.early.read(True)
    _, held = reader.inputs()
    tensors = []
    with np.load(data.PATH, allow_pickle=False) as f:
        assert (
            str(f["train"]) == fit.early.seal.hist.TRAIN and str(f["held"]) == data.HELD
        )
        for name, d in (("train", train), ("held", held)):
            v, p, c = data.contrasts(d[0], d[4])
            for k, x in (("Previous", v), ("Past", p), ("Current", c)):
                np.testing.assert_array_equal(f[name + k], x)
            values = np.concatenate(
                [d[4][:2] / 2, np.broadcast_to(p, c.shape), c], axis=-2
            )
            tensors.append(torch.from_numpy(values.reshape(2, -1, 24)))
    return train, held, *tensors


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = fit.prepare(Path(sys.argv[1]), load_inputs=inputs)
    _, held = reader.inputs()
    before = held[1] < 1
    off = held[3][:2, before]
    chosen = doc["prob"][:, :, before]
    np.testing.assert_allclose(
        chosen, np.broadcast_to(off, chosen.shape), atol=1e-10, rtol=0
    )
    doc.update(
        training=np.array(fit.early.seal.hist.TRAIN),
        held=np.array(data.HELD),
        contrasts=np.array(LOCK),
    )
    fit.io.save(doc, times, PATH, TIMES, 1774)
