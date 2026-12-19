"""R3240–3243. Check a historical replay and independently recalculate strata."""

import json

import numpy as np
import rtm_carry_online_current_second_trial as trial
import torch

seal = trial.seal
bounded = seal.frozen.bounded
gate = trial.gate


def replay():
    path = seal.SEAL.with_name("rtm-autoresearch-3226-second-bounded.json")
    assert (
        seal.sha(path)
        == "eb864ee5acba12ccb22855dbc502c53cbf0c0e7cb2230b3f880a0a2dbaa18813"
    )
    scores, gain, masks = bounded.inputs(gate.LOCK)
    expected = json.loads(path.read_text())["pilot"]
    doc = trial.score(scores[-1], gain[-1], {k: v[-1] for k, v in masks.items()})
    assert not doc["pass"]
    for tag, row in expected["rows"].items():
        assert row["count"] == doc["rows"][tag]["count"]
        for k, v in row["mean"].items():
            assert abs(v - doc["rows"][tag]["mean"][k]) < 1e-15
    for key, v in expected["readRate"].items():
        assert abs(doc["parts"][key]["readRate"] - v) < 1e-15
    for key, v in doc["tests"].items():
        env, s, k, b = key.split("/")
        m = expected["rows"][env + "/" + s + "/all"]["mean"]
        assert abs(v["mean"] - m[k] + m[b]) < 1e-15
    print("240 historical means, 36 contrasts and four execution rates checked")


def check(doc):
    assert doc["requests"] == 16384 and len(set(doc["sources"].values())) == 8
    assert doc["seal"] == seal.panel.digest(json.loads(seal.SEAL.read_text()))
    labels = json.loads(seal.SEAL.read_text())["decisions"]
    for i, env in enumerate(gate.prior.ENVS):
        for t, s in enumerate(trial.SCHEDULES):
            r = labels[t * 8 + i * 4 : t * 8 + i * 4 + 4]
            tag = f"{env}/{s}"
            assert np.mean([x[1] for x in r]) == doc["parts"][tag]["readRate"]
            row = doc["rows"][tag + "/all"]
            assert row["count"] == 8192
            m = row["mean"]
            assert (
                abs(m["internal"] - m["error"] - sum(doc["parts"][tag]["switch"][1:]))
                < 1e-15
            )
            for k in trial.NAMES:
                if k != "internal":
                    assert (
                        abs(
                            m["internal"]
                            - m[k]
                            - doc["tests"][tag + "/internal/" + k]["mean"]
                        )
                        < 1e-15
                    )
    passed = all(
        t["lower"] is not None and t["lower"] > 0 for t in doc["tests"].values()
    ) and all(
        row["mean"]["internal"] >= 0
        for tag, row in doc["rows"].items()
        if not tag.endswith("/all")
    )
    assert passed == doc["pass"]
    print("signed-panel decision and 36 effects checked")


if __name__ == "__main__":
    torch.set_num_threads(1)
    replay()
    path = seal.SEAL.with_name("rtm-autoresearch-3246-second-trial.json")
    if path.exists():
        check(json.loads(path.read_text()))
