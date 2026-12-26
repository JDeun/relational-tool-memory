"""R5736. Equal-weight comparison after masking only four duration inputs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_transfer as transfer

score, policy = transfer.score, transfer.policy
REG = "ca6f4ac9ad0ed6eeba1c8b02316fb7ed7138e4d7"
LOCK = "e489e95d115b9c30377eb7f6884b8e2a52207e4f8d057294fc59360a4a4dbe89"
DEST = score.path(5736, "masked")
KEYS = ("run", "registration", "source", "inputs", "predictions", "seeds", "arms")


def base():
    score.source.prev.verify(transfer.DEST, LOCK)
    score.source.prev.verify(score.fit.DEST, score.FITTED)
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    with np.load(transfer.DEST.with_suffix(".npz")) as f:
        return {
            k: f[k]
            for k in ("x", "probs", "ids", "start", "duration", "y", "pr", "trust_use")
        }


def project(source):
    x = policy.blank(source)
    np.testing.assert_array_equal(x[:, 0, 4:], source[:, 0, 4:])
    np.testing.assert_array_equal(x[:, 1], source[:, 1])
    np.testing.assert_array_equal(x[:, 0, :4], 0)
    return x


def report():
    data = base()
    x = project(data["x"])
    digest = hashlib.sha256(score.pack(x)).hexdigest()
    with np.load(score.fit.RAW) as w, np.load(score.train.RAW) as tr:
        # Supply no labels from recent completions to any masked predictor.
        direct = policy.direct.predict(
            w, project(tr["x"]), tr["y"], x, np.zeros((len(x), 4), dtype=int)
        )
        direct[:, :, 1] = direct[:, :, 0]
        pred, locks = zip(
            *(score.validate_reader(5736, b, digest, x, w["order"]) for b in range(2)),
            strict=True,
        )
    probs = np.stack([np.concatenate((p, direct), 2) for p in pred], 1)
    freq = score.ARMS.index("frequency")
    np.testing.assert_array_equal(probs[..., freq, :], data["probs"][..., freq, :])
    np.testing.assert_array_equal(probs[..., freq + 1, :], probs[..., freq, :])
    for name in ("wrongPeer", "restored"):
        np.testing.assert_allclose(
            probs[..., score.ARMS.index(name), :], probs[..., 0, :], rtol=0, atol=1e-8
        )
    values = score.loss.score(probs, data["y"])
    doc = {
        "run": 5736,
        "registration": REG,
        "source": LOCK,
        "inputs": digest,
        "predictions": locks,
        "arms": score.ARMS,
        "seeds": score.live.SEEDS,
        "means": values.mean(0).tolist(),
        "fields": score.loss.FIELDS,
        "axes": "R5735 order for samples, backbones, seeds, arms and fields",
    }
    return doc, {"x": x, "probs": probs, "values": values, "ids": data["ids"]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path)
    dest = parser.parse_args().features
    if dest:
        buf = score.pack(project(base()["x"]))
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(buf)
        if dest.read_bytes() != buf:
            raise ValueError("Changed masked projection")
        print(score.check.sha(dest))
    else:
        score.source.store_results(*report(), DEST, KEYS)
