"""R5931. Hash all six numeric inputs without labels and optionally stage model files."""

import sys
from pathlib import Path

import numpy as np
import rtm_exemplar_data as data
import rtm_exemplar_seal as seal
import rtm_exemplar_trial as trial
from rtm_prefix_transfer_data import file

io = data.io
DEST = file(5931, "exemplar-input")


def report(folder=None):
    keys, sources, bytes_ = [], [], []
    prior = None
    for i in range(2):
        meta = data.metadata(i)
        x = data.build(i)
        if prior is not None:
            for key in ("notes", "messages", "prompts"):
                np.testing.assert_array_equal(x[key], prior[key])
        prior = x
        y = trial.training(x)
        assert y.shape == (16, 4) and y.dtype == np.bool_
        values = {k: x[k] for k in seal.INPUTS}
        key = seal.digest(values)
        keys.append(key)
        sources.append(meta)
        bytes_.append(sum(v.nbytes for v in values.values()))
        if folder is not None:
            folder.mkdir(exist_ok=True, parents=True)
            io.save(
                folder / (meta["name"] + ".json"),
                dict(meta, seal=key, registration=seal.REG),
                values,
            )
    return {
        "run": 5931,
        "registration": seal.REG,
        "sources": sources,
        "axes": "values and payloadBytes in Qwen,Gemma order. Rebuild transient six numeric arrays from pinned sources.",
    }, {
        "values": np.array(keys),
        "payloadBytes": np.array(bytes_),
        "seed": np.array(data.SEED),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if len(sys.argv) == 2:
        report(Path(sys.argv[1]))
    else:
        io.save(DEST, *report())
