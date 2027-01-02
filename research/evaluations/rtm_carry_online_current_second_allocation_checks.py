"""R3202. Pair symmetry, full joint losses, exact budgets and cross-study identities."""

import json

import numpy as np
import rtm_carry_online_current_second_pairs as pair
import torch


def validate():
    rng = np.random.default_rng(320203)
    score = rng.integers(0, 5, (6, 9))
    loss = rng.normal(size=(6, 9, 64))
    m, _ = pair.allocate(score)
    other, _ = pair.allocate(-score)
    np.testing.assert_array_equal(m + other, np.ones_like(m))
    for i in range(0, 6, 2):
        ref = np.zeros(64)
        for a in range(9):
            for b in range(9):
                val = loss[i, a] if score[i, a] > score[i + 1, b] else loss[i + 1, b]
                if score[i, a] == score[i + 1, b]:
                    val = 0.5 * (loss[i, a] + loss[i + 1, b])
                ref += pair.W[a] * pair.W[b] * val
        alt = np.einsum("hp,hpr,p->r", m[i : i + 2], loss[i : i + 2], pair.W)
        np.testing.assert_allclose(ref, alt, rtol=0, atol=1e-14)
    # Pair sums are constant, though members vary in opposite directions.
    e = rng.normal(size=(5, 64))
    sample = np.stack([e, 1 - e], -1).reshape(5, 128, 1)
    _, draws = pair.bootstrap(sample, 320201)
    np.testing.assert_allclose(draws, 0.5, atol=1e-15, rtol=0)


def verify(doc):
    def read(name):
        path = pair.study.fit.PATH.with_name("rtm-autoresearch-" + name + ".json")
        return json.loads(path.read_text())

    five = read("3178-second-replication")
    pilot = read("3170-second-score")
    for group in ("five", "pilot"):
        for tag, row in doc[group]["rows"].items():
            key, phase = tag.rsplit("/", 1)
            old = (
                five["rows"][tag]["mean"]
                if group == "five"
                else pilot["strata"][key]["rows"][phase]["gain"]
            )
            assert (
                abs(row["mean"]["random"] - 0.5 * (old["recent"] - old["first"]))
                < 1e-15
            )
    for n, v in doc["audit"].items():
        np.testing.assert_array_equal(pair.order(int(n)), v["ids"])
        m = np.array(v["marginal"])
        assert m.min() >= 0 and m.max() <= 1
        paid = (m @ pair.W).reshape(2, len(doc["names"]), 128, 2).sum(-1)
        np.testing.assert_array_equal(paid, np.ones_like(paid))
    print("48 baseline identities and all pair budgets verified")


if __name__ == "__main__":
    torch.set_num_threads(1)
    validate()
    verify(
        json.loads(
            pair.study.fit.PATH.with_name(
                "rtm-autoresearch-3202-second-allocation.json"
            ).read_text()
        )
    )
