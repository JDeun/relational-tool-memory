"""R1407. Infer reliability from eight disjoint histories without their target labels."""

import json
import math
from itertools import product

import numpy as np
import rtm_trust_unique_prevalence as sensitivity
import torch

trial = sensitivity.trial
root, b, digest = trial.root, trial.b, trial.digest
PATH = root / "rtm-autoresearch-1407-pool.json"
DESIGN = [(k, r) for k in range(5) for r in range(1 if k in (0, 4) else 4)]


def infer(logs):
    s = np.asarray(logs, dtype=float)
    assert s.shape == (8,) and np.isfinite(s).all()
    # Drop a common likelihood factor separately for each history.
    z = np.stack([np.exp(-np.maximum(s, 0)), np.exp(np.minimum(s, 0))])
    q, w = np.polynomial.legendre.leggauss(5)
    r = (1 + q) / 2
    f = w * np.prod((1 - r[:, None]) * z[0] + r[:, None] * z[1], 1)
    mean = float(f @ r / f.sum())
    total = 0.0
    mass = 0.0
    for flags in product((0, 1), repeat=8):
        k = sum(flags)
        a = float(z[flags, np.arange(8)].prod()) / (9 * math.comb(8, k))
        total += a
        mass += a * (k + 1) / 10
    assert abs(mean - mass / total) < 1e-12 and 0.1 - 1e-12 <= mean <= 0.9 + 1e-12
    return mean, float(np.mean(z[1] / z.sum(0)))


def select(v, flags, k, offset):
    assert len(flags) == 16 and (k, offset) in DESIGN
    ids = []
    for start in (0, 8):
        for flag, n in ((True, k), (False, 4 - k)):
            pool = [j for j in range(start, start + 8) if bool(flags[j]) == flag]
            assert len(pool) == 4
            pool.sort(key=lambda j: digest(["R1407", v, start, flag, j]))
            ids.extend((pool[offset:] + pool[:offset])[:n])
    assert len(set(ids)) == len(ids) == 8 and sum(flags[j] for j in ids) == 2 * k
    return sorted(ids)


def arrange(entries, linked):
    assert len(entries) == len(linked) == 16
    result = []
    for j, item in enumerate(entries):
        v = item["version"]
        assert v == 1381 + j
        # The other collection domain within this same family and time panel.
        source = j ^ 4
        old = entries[source]
        u = old["version"]
        assert source // 8 == j // 8 and abs(source - j) == 4
        assert trial.fresh.FAMILIES[v] == trial.fresh.FAMILIES[u]
        assert not set(old["ids"]).intersection(item["ids"])
        assert not set(old["instances"]).intersection(item["instances"])
        logs = np.asarray(old["odds"])[:, -1]
        schedule = []
        for k, offset in DESIGN:
            ids = select(u, linked[source], k, offset)
            s = logs[ids]
            mean, simple = infer(s)
            schedule.append(
                {
                    "levels": k,
                    "offset": offset,
                    "ids": ids,
                    "logs": s.tolist(),
                    "estimated": mean,
                    "simple": simple,
                }
            )
        result.append({"version": v, "source": u, "schedule": schedule})
    return result


def prepare():
    assert trial.digest(json.loads(trial.SEAL.read_bytes())) == sensitivity.KEY
    trial.verify.publication([trial.SEAL, *trial.files()], sensitivity.HEAD)
    obs = trial.b.fresh.read(trial.panel.OBS)
    direct = trial.b.fresh.read(trial.panel.DIRECT)
    seal = json.loads(trial.SEAL.read_bytes())
    assert digest(obs) == seal["observations"] == direct["observations"]
    assert digest(direct) == seal["direct"]
    flags = []
    for item in obs["entries"]:
        v = item["version"]
        with trial.fresh.active(v):
            flags.append(list(trial.panel.assigned(v, item["data"], verify=True)))
    return {
        "run": 1407,
        "source": sensitivity.KEY,
        "design": list(map(list, DESIGN)),
        "domains": arrange(direct["entries"], flags),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("x") as f:
            json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    assert json.loads(PATH.read_bytes()) == doc
    print(digest(doc), len(doc["domains"]), len(DESIGN))
