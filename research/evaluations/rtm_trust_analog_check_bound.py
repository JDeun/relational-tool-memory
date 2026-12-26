"""R1829. Best possible value of one optional, perfect record correction."""

import json
import sys

import numpy as np
import rtm_trust_analog_check_score as score
import torch

trial, mem, grade = score.trial, score.mem, score.grade


def ceiling(clean, dirty):
    assert dirty.shape == (7, len(clean))
    return np.maximum(dirty - clean, 0).reshape(7, -1, 7).mean((0, 2))


def evaluate(lock):
    path = mem.data.root / "rtm-autoresearch-1828-verify.json"
    assert mem.data.seal.sha(path) == lock
    ref = json.loads(path.read_text())
    assert mem.data.seal.sha(trial.PATH) == ref["raw"]
    rows, _ = mem.inputs()
    panels = {}
    with np.load(trial.PATH, allow_pickle=False) as f:
        for key, _, _, y, valid, _ in grade.prior.pools():
            for e in grade.RATES:
                for k, s in zip(trial.ARMS, f[key], strict=True):
                    clean, dirty = score.costs(s, rows[key], y, e)
                    possible = ceiling(clean, dirty)
                    for i, phase in enumerate(("usual", "shifted")):
                        name = key + "_" + phase
                        data = panels.setdefault(name, {}).setdefault(str(e), {})
                        active = np.arange(256) // 128 == i
                        for tag, m in (("matched", valid), ("mismatch", ~valid)):
                            p = ref["panels"][name][str(e)][tag]
                            subset = active & m
                            assert subset.sum() == 64
                            upper = float(possible[subset].mean())
                            none = p[k + "_none"]["brier"]
                            optimal = none - upper
                            assert optimal >= -1e-12
                            assert all(
                                optimal <= v["brier"] + 1e-12
                                for method, v in p.items()
                                if method.startswith(k + "_")
                            )
                            data.setdefault(tag, {})[k] = {
                                "upper": upper,
                                "bestBrier": optimal,
                                "bestGainOverWeight": p["weight"]["brier"] - optimal,
                                "alwaysCorrect": none - p[k + "_perfect"]["brier"],
                                "weighted": none - p[k + "_weighted"]["brier"],
                            }
    return {"run": 1829, "lock": lock, "oracle": True, "panels": panels}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
