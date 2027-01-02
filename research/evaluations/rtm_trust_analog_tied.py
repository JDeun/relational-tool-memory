"""R1845. Retain the pre-reply mass but let the baseline split active causes."""

import json

import numpy as np
import rtm_trust_analog_contrast as contrast
import torch

phase = contrast.phase
tilt = phase.tilt
REF = "1750734cf77d7971892896c30badaa1cd2bbc1b861ac5a4cd01f4a35c9bb5539"


def tie(masked, w):
    m = masked.reshape(-1, 4, 2).sum(-1)
    mass = m[:, 1:3].sum(-1)
    total = (m[:, 1:3] * w[..., 1:3]).sum(-1)
    both = np.divide(total, mass, out=np.ones_like(total), where=mass > 0)
    result = w.copy()
    result[..., 1:3] = both[..., None]
    np.testing.assert_allclose(
        (m * result).sum(-1), (m * w).sum(-1), atol=1e-12, rtol=0
    )
    return result


def risks(pair, j, y, w, check=False):
    p, _ = tilt.causes.verify(pair, 0.1, w)
    if check:
        baseline = j.sum(-1)
        updated = tilt.causes.tilt(j, w[:, None])[0].sum(-1)
        np.testing.assert_allclose(
            updated[..., 1] * baseline[..., 2],
            updated[..., 2] * baseline[..., 1],
            rtol=0,
            atol=1e-12,
        )
    cost = (p - y.ravel()) ** 2
    v = 0.9 * cost[:, 0] + 0.1 * cost[:, 1]
    return (0.5 * v[0] + 0.5 * v[1:].mean(0)).reshape(y.shape)


def report():
    path = phase.mem.data.root / "rtm-autoresearch-1843-supervise.json"
    sha = phase.mem.data.seal.sha
    assert sha(path) == REF and sha(contrast.aux.PATH) == contrast.LOCK
    ref = json.loads(path.read_text())["panels"]["mixture"]
    draws = phase.grade.source.grade.score.draws()
    rows, _ = phase.mem.inputs()
    panels = {}
    with np.load(contrast.aux.PATH, allow_pickle=False) as f:
        for key, y, valid, stage in phase.phases():
            pair = rows[key]
            j, _ = tilt.causes.joint(pair, 0.1)
            data = {}
            for arm, s in zip(tilt.ARMS, f[key], strict=True):
                if arm not in ("internal", "direct", "permuted"):
                    continue
                w = tilt.factors(torch.from_numpy(s[1])).numpy()
                data["aux_" + arm + "_after"] = risks(pair, j, y, w)
                data["tied_" + arm] = risks(pair, j, y, tie(pair[0][2], w), True)
            data["weight"] = risks(pair, j, y, np.ones_like(w))
            for i, period in enumerate(("usual", "shifted")):
                name = key + "_" + period
                panels[name] = {}
                for label, m in (("matched", valid), ("mismatch", ~valid)):
                    sel = m & (np.arange(256) // 128 == i)
                    block = panels[name][label] = {}
                    for k, v in data.items():
                        row = phase.grade.source.grade.compare(
                            (v - data["tied_internal"])[sel].mean(1), draws
                        )
                        del row["better"]
                        row["tool"] = float(v[sel].mean())
                        row["byStage"] = {}
                        for t in range(5):
                            take = sel[:, None] & (stage == t)
                            val = float(v[take].mean()) if take.any() else None
                            row["byStage"][str(t)] = {"tool": val, "n": int(take.sum())}
                            if not k.startswith("tied_"):
                                old = ref[name]["0.1"]["phase"][label][k]["byStage"][
                                    str(t)
                                ]
                                assert old["n"] == take.sum()
                                if val is not None:
                                    assert abs(old["tool"] - val) < 1e-12
                        block[k] = row
    return {
        "run": 1845,
        "development": True,
        "reference": REF,
        "source": contrast.LOCK,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
