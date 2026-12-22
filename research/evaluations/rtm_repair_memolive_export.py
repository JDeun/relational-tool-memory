"""Extract the three internal adapter matrices without any prompts or evaluation outputs."""

import json

import numpy as np
import rtm_repair_memolive_data as src

ROOT = src.io.ROOT.parent / "models" / "r7459"


def build(name):
    n = 7448 + src.MODELS.index(name)
    archive = src.prior.file(n, name)
    raw = src.io.load(archive, src.PINS[n])
    metadata = json.loads(archive.read_text())
    if metadata["name"] != name or metadata["run"] != n:
        raise ValueError("Different training source")
    params = {k: raw["internal_" + k] for k in src.WEIGHTS}
    test = src.io.load(src.DEST, src.PINS[7459])
    for k, w in params.items():
        np.testing.assert_array_equal(w, test[name + "_" + k])
    info = {
        "model": name,
        "revision": metadata["revision"],
        "source": src.PINS[n],
        "ids": metadata["ids"],
        "params": sum(v.size for v in params.values()),
        "format": "memolearn-rank8-v1",
    }
    return info, params


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in src.MODELS:
        src.io.save(ROOT / (name + ".json"), *build(name))
