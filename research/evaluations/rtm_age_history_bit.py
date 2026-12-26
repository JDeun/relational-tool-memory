"""R1158–59. Store one bit of model-adjusted evidence for an attribution audit."""

import argparse

import numpy as np
import rtm_age_history_swap_score as base
import torch

swap = base.test
test = swap.test


def archive(model):
    name = "1159-" + model if model else "1158"
    return test.root / f"rtm-autoresearch-{name}-bits.json.gz"


def bits(log, s):
    s = np.asarray(s).reshape(-1, 64)
    assert s.shape == log.shape
    return (log[:, 31] + 16 * s[:, 31] > 0).astype(int)


def choose(x, links, ids, table):
    z = np.log(x[swap.INDEX][..., 1]) - np.log(x[swap.INDEX][..., 0])
    a = links[ids]
    return {
        "table": swap.audit.ties(swap.pairing(a, z, table)),
        "bit": swap.audit.ties(((z > 0) != a).astype(float)),
        "rotated": swap.audit.ties(swap.pairing(np.roll(a, 1), z, table)),
    }


def prepare(model):
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE
    log = test.prior.log_change(doc["held"]["x"]).reshape(-1, 64)
    table, ref, _ = swap.inputs()
    if model:
        proof, meta = test.prior.load_model(model)
        key = meta["sha256"]
        rows = {model: proof["residual"]}
        for k in ("currentOnly", "removed", "retracted", "restored"):
            expected = bits(log, rows[model]) if k == "restored" else ref
            np.testing.assert_array_equal(bits(log, proof[k]), expected)
    else:
        raw = test.b.fresh.read(test.direct.PATH)
        key = test.digest(raw)
        assert key == test.prior.trial.FROZEN
        rows = {k: np.array(v["s"]) for k, v in raw["outputs"].items()}
        rows["off"] = np.zeros(12288)
    history = test.b.fresh.read(swap.audit.study.archive(None))
    assert test.digest(history) == swap.audit.stream.DIRECT
    previous = test.b.fresh.read(swap.PATH)
    assert test.digest(previous) == base.LOCK
    entries = {}
    for name, s in rows.items():
        bit = bits(log, s)
        alt = log.copy()
        alt[:, 32:] = np.nan
        fake = s.reshape(-1, 64).copy()
        fake[:, 32:] = np.nan
        np.testing.assert_array_equal(bit, bits(alt, fake))
        if name == "off":
            np.testing.assert_array_equal(bit, ref)
        blocks = []
        for prior, (plan, start, _, x, _, _) in zip(
            previous["rows"], swap.audit.blocks(history), strict=True
        ):
            idx = np.asarray(plan["layouts"]["blocked"]["order"])[start : start + 16]
            ids = np.array(plan["take"])[idx]
            choices = choose(x, bit, ids, table)
            if name == "off":
                for k in ("table", "bit"):
                    np.testing.assert_array_equal(choices[k], prior["choices"][k])
            blocks.append({k: v.tolist() for k, v in choices.items()})
        entries[name] = {
            "flipped": [
                int((bit[i] != ref[i]).sum()) for i in (slice(128), slice(128, None))
            ],
            "bits": bit.tolist(),
            "blocks": blocks,
        }
    return {
        "run": 1159 if model else 1158,
        "model": model,
        "source": key,
        "reference": base.LOCK,
        "entries": entries,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    m = parser.parse_args().model
    path = archive(m)
    assert not path.exists()
    doc = prepare(m)
    test.b.fresh.write(path, doc)
    print(m, test.digest(doc))
