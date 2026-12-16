"""R885. Run the locked R877/880/883 comparisons on a third backbone."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_staged as stages
import torch

choice = stages.choice
periods = choice.periods
b, ROOT = choice.b, choice.ROOT
NAME = "gemma-e2b"


def read(v, tag):
    return json.loads((ROOT / f"rtm-autoresearch-{v}-{tag}.json").read_bytes())


def evaluate(path):
    s, key = periods.signed.published()
    source, _, rows = periods.prepare(s, key)
    assert source == b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    ref = read(877, "periods")
    proof = b.fresh.read(path)
    assert proof["model"] == NAME and proof["inputs"] == ref["inputDigest"]
    earlier = b.fresh.read(ROOT / "rtm-autoresearch-750-gemma-e2b.json.gz")
    for field in ("bridge", "public"):
        assert proof["bridgeConfig"][field] == earlier[field]
    assert proof["report"] == earlier["report"]
    assert proof["bridgeConfig"]["layer"] == "model.language_model.layers.16"
    result = periods.audit.evaluate([path], source, rows, s, key, 885)
    x = np.asarray([r["x"] for r in source["sets"][4:]]).reshape(2, 128, 8, 16)
    y = periods.audit.labels(rows[4:], s, key).reshape(2, 128, 8)
    novel = np.array([r["novel"] for r in rows[4:]], bool).reshape(2, 128)
    truth = choice.verify()
    control = periods.audit.controls(source["sets"], symmetric=False)
    p = proof["predictions"]
    pred = control | {"base": p["base"], NAME: p["anchored"], NAME + "Removed": p["removed"]}
    joint = {}
    split = {}
    for i, tag in enumerate(("827", "848")):
        panel = {k: np.asarray(v).reshape(2, 128, 8)[i] for k, v in pred.items()}
        joint[tag] = choice.evaluate(x[i], panel, truth[i], y[i], novel[i], (NAME,))
        scores = choice.scores(x[i, :, :2], {k: v[:, :2] for k, v in panel.items() if k != NAME + "Removed"})
        _, off, on, p0 = choice.decode(x[i])
        full = np.where(truth[i, :, None], on, off)
        errors = stages.losses(scores, (p0 - y[i]) ** 2, (full - y[i]) ** 2)
        split[tag] = stages.assess(errors, novel[i], (NAME,))
        for new, old in (
            (joint[tag], read(880, "intervene")["panels"][tag]),
            (split[tag], read(883, "staged")["panels"][tag]),
        ):
            for k, v in new["brier"].items():
                if not k.startswith(NAME):
                    np.testing.assert_allclose(v, old["brier"][k], rtol=0, atol=1e-12)
        for k in ("linear", "bilinear", "base", "prior"):
            z = result["models"][NAME]["panels"][tag]["brier"][k]
            a = ref["models"]["olmo-1b"]["panels"][tag]["brier"][k]
            np.testing.assert_allclose(z, a, rtol=0, atol=1e-8)
    return result | {
        "simulatedNotices": True,
        "immediate": joint,
        "staged": split,
        "immediatePass": all(d["models"][NAME]["pass"] for d in joint.values()),
        "stagedPass": all(d["models"][NAME]["pass"] for d in split.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proof", type=Path, default=ROOT / f"rtm-autoresearch-885-{NAME}.json.gz")
    torch.set_num_threads(1)
    b.decoder.print_report(evaluate(p.parse_args().proof))
