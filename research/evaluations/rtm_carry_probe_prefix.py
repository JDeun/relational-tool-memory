"""R1898. Move evidence before the two memory positions so their keys can depend on it."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_probe_context as prior
import torch

study = prior.study
base = prior.base
LOCK = "d929d09fcd8bbbf9ec596f6ba3442f9eda0b9b71077fa4e0c7e79536f47a0372"
PATH = prior.PATH.with_name("rtm-autoresearch-1898-prefix.npz")
TIMES = PATH.with_name("rtm-autoresearch-1898-times.json")
PROMPTS = tuple(
    "Later evidence "
    + s.split(" Later evidence ")[1].removesuffix(" State:")
    + " "
    + base.PROMPT
    for s in prior.PROMPTS
)


def validate(d):
    states = d["memoryStates"]
    assert states.shape == (2, 3, 2, 1024) and np.isfinite(states).all()
    assert d["positions"].shape == (2, 3, 2) and d["lengths"].shape == (2, 3)
    np.testing.assert_array_equal(d["positions"][0], np.tile([3, 7], (3, 1)))
    assert (d["positions"][1] > d["positions"][0]).all()
    assert (d["positions"][:, :, 1] < d["lengths"]).all()
    assert (d["positions"][:, :, 0] < d["positions"][:, :, 1]).all()
    assert np.ptp(states[0], axis=0).max() <= 1e-6
    for i, j in ((0, 1), (1, 2), (0, 2)):
        assert (abs(states[1, i] - states[1, j]).max(-1) > 1e-5).all()


class PrefixReader(prior.Reader):
    def __init__(self, path):
        super().__init__(path, PROMPTS)
        states = []
        lengths = []
        positions = [[[3, 7]] * 3, self.positions]
        for prompts, slots in zip((prior.PROMPTS, PROMPTS), positions, strict=True):
            for prompt, pair, r in zip(prompts, slots, self.readers, strict=True):

                def capture(_module, args, kwargs, pair=pair):
                    h = kwargs["hidden_states"]
                    lengths.append(h.size(1))
                    states.append(h[0, pair].detach().clone().numpy())

                a = r.base
                with a.attn.register_forward_pre_hook(capture, with_kwargs=True):
                    base.attention.precision.forward(
                        self.model, a.last, a.norm, prompt, 1
                    )
        self.diagnostics = {
            "positions": np.asarray(positions),
            "memoryStates": np.stack(states).reshape(2, 3, 2, 1024),
            "lengths": np.asarray(lengths).reshape(2, 3),
        }
        print(
            self.diagnostics["lengths"],
            self.positions,
            np.ptp(self.diagnostics["memoryStates"], axis=1).max((1, 2)),
            flush=True,
        )
        validate(self.diagnostics)


def compare(doc, old):
    for k in (
        "source",
        "held",
        "names",
        "trained",
        "lag",
        "schedule",
        "trainContext",
        "heldContext",
        "ordinary",
        "checkNames",
    ):
        np.testing.assert_array_equal(doc[k], old[k])
    assert tuple(doc["prompts"]) == PROMPTS
    i = prior.KINDS.index("direct")
    for k in ("weights", "loss", "predictions"):
        np.testing.assert_array_equal(doc[k][i], old[k][i])
    validate(doc)


def prepare(path):
    assert study.sha(prior.PATH) == LOCK
    doc, times = prior.prepare(path, reader_type=PrefixReader)
    assert str(doc["prior"]) == prior.LOCK
    doc["prior"] = np.array(LOCK)
    with np.load(prior.PATH, allow_pickle=False) as old:
        compare(doc, old)
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(study.sha(PATH), doc["checks"])
