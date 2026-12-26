"""R1173. Spend one audit on the expected change to the next episode's rate."""

import numpy as np
import rtm_link_score as score
import torch

study, test = score.study, score.test
swap = study.swap
audit = swap.audit
PATH = test.root / "rtm-autoresearch-1173-choices.json.gz"


def posterior(bits, obs, table):
    i, j = swap.I, swap.J
    z = swap.encode(np.log(obs[..., 1]) - np.log(obs[..., 0]))
    a = table[bits[i], z[:, j]] * table[bits[j], z[:, i]]
    b = table[bits[i], z[:, i]] * table[bits[j], z[:, j]]
    weights = a / b
    return weights / weights.sum(1, keepdims=True)


def changes(w, obs):
    assert obs.shape[1:] == (16, 2)
    base = audit.replay(w, obs)[0]
    corrected = audit.replay(w, obs[:, swap.INDEX])[0]
    return (((corrected - base[:, None]) * audit.NODES).sum(-1)) ** 2


def choose(w, obs, codes):
    # No clean reference, pair ID, episode ID, later observation or label.
    diff = np.concatenate(
        [changes(w, x) for x in np.array_split(obs, (len(obs) + 9) // 10)]
    )
    result = {
        "no_bit": audit.ties((diff / len(swap.I)) @ swap.MASK),
        "uniform": np.full((len(obs), 16), 1 / 16),
    }
    for name, (bits, table) in codes.items():
        p = posterior(bits, obs, table)
        result[name + "_hit"] = audit.ties(p @ swap.MASK)
        result[name + "_value"] = audit.ties((p * diff) @ swap.MASK)
    return result


def prepare():
    pre = test.b.fresh.read(study.PATH)
    assert test.digest(pre) == score.LOCK
    history = test.b.fresh.read(audit.study.archive(None))
    assert test.digest(history) == pre["plans"] == audit.stream.DIRECT
    entries = {k: pre["rows"][k] for k in ("off", "threshold", "codebook")}
    blocks = []
    for j, (plan, start, w, x, _, _) in enumerate(audit.blocks(history)):
        order = np.array(plan["layouts"]["blocked"]["order"])[start : start + 16]
        ids = np.array(plan["take"])[order]
        codes = {
            k: (np.array(v["bits"])[ids], np.array(v["table"]))
            for k, v in entries.items()
        }
        choices = choose(w, x[swap.INDEX], codes)
        for k, v in entries.items():
            np.testing.assert_array_equal(choices[k + "_hit"], v["blocks"][j]["own"])
        blocks.append({k: a.tolist() for k, a in choices.items()})
    assert len(blocks) == 128
    return {"run": 1173, "inputs": score.LOCK, "plans": pre["plans"], "blocks": blocks}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc))
