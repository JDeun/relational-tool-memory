"""R1027. Transfer the two fixed stages to the matched cause pairs."""

import argparse
import json

import numpy as np
import rtm_record_episode as episode
import torch

prior, b, digest, root = episode.prior, episode.b, episode.digest, episode.root
project = prior.teacher
cal = prior.cal
PATH = root / "rtm-autoresearch-1027-forecasts.json.gz"
SOURCE = "050badad025b9928861404689bbcd71071afee0722de63bee94cf76a7575d5fc"


def prepare():
    locked = b.fresh.read(episode.PATH)
    assert digest(locked) == SOURCE
    data, old = cal.task.load()
    states = (
        torch.tensor(data["held"]["x"], dtype=torch.float64).reshape(
            2, 4, 8, 2, 64, 2, 4, 2
        )
        * 2
    )
    _, h = cal.training(old)
    direct = b.fresh.read(cal.task.direct.PATH)
    assert digest(direct) == prior.study.BILINEAR
    bilinear = np.array(direct["outputs"]["bilinear"]["discount"])
    outputs = {}
    for name, row in locked["outputs"].items():
        x, f = episode.features(states, h, name)

        def predict(info, inputs=x):
            return (
                (inputs @ torch.tensor(info["coef"], dtype=torch.float64))
                .sigmoid()
                .numpy()
            )

        if name == "single":
            outputs[name] = {"r": predict(row["fit"]).tolist()}
            continue
        e, d = predict(row["first"]), predict(row["second"])
        r = e * d
        a = e * (1 - d) * f.numpy()
        assert np.all((a >= 0) & (a + r <= 1 + 1e-12))
        outputs[name] = {
            "r": r.tolist(),
            "active": a.tolist(),
            "reuse": ((1 - r) * bilinear).tolist(),
        }
    return {
        "run": 1027,
        "source": SOURCE,
        "states": cal.task.DIGEST,
        "outputs": outputs,
    }


def inputs():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    data, p, w, original, r, y, phase, _ = project.limit.inputs()
    source = b.fresh.read(project.PATH)
    assert (
        digest(source)
        == json.loads((root / "rtm-autoresearch-1022-project.json").read_bytes())[
            "forecasts"
        ]
    )
    for k, record in source["outputs"].items():
        p[k], w[k] = np.asarray(record["p"]), np.asarray(record["discount"])
    _, visible = cal.reuse.paired.gap.visibility(phase)
    for key, row in doc["outputs"].items():
        r[key] = np.array(row["r"])
        if key == "single":
            continue
        for suffix, field in (("", "active"), ("_reuse", "reuse")):
            k = key + suffix
            w[k] = np.array(row[field])
            p[k] = (p["apply"] + w[k] * (p["ignore"] - p["apply"])).clip(0, 1)
    for value in (*r.values(), *w.values(), *p.values()):
        np.testing.assert_allclose(
            value[..., 0, :][~visible], value[..., 1, :][~visible], atol=1e-12, rtol=0
        )
    return data, p, w, original, r, y, phase, digest(doc)


def report():
    _, p, w, _, r, y, phase, key = inputs()
    name = "conditional"
    result = cal.reuse.identify(r[name], phase)
    result["run"] = 1027
    result["comparisons"] = {
        k: float(((v - (phase >= 3)) ** 2).mean()) for k, v in r.items()
    }
    result["pass"] = result["pass"] and all(
        result["brier"] < v for k, v in result["comparisons"].items() if k != name
    )
    return {
        "run": 1027,
        "forecasts": key,
        "heldTargets": 8192,
        "newTargets": 0,
        "identification": result,
        **cal.score.evaluate(p, w, y, phase, name),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = prepare()
        b.fresh.write(PATH, row)
        print(digest(row))
    else:
        b.decoder.print_report(report())
