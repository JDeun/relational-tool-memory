"""R8925. Oracle selection among measured outputs, never a deployable estimate."""

import numpy as np
import rtm_repair_memodayceiling4_data as data
import rtm_repair_memodaythin_data as thin
from rtm_repair_memodayonestate_score import _codes


def summarize(lock, truth):
    pred = _codes(lock["pred"], (2, 7, 64, 4), 2)
    iv = _codes(lock["intervention"], (2, 4, 64, 4), 2)
    target = _codes(truth["target"], (64, 4), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    collision = reports[:, :, 0] != reports[:, :, 1]
    np.testing.assert_array_equal(iv[:, 0], pred[:, 3])
    direct = pred[:, 1] == target
    direct_hits = direct.sum((1, 2))
    correct = np.concatenate((pred[:, 3:6], iv[:, 1:2]), axis=1) == target
    caps = []
    requests = []
    for k in (3, 4):
        panel = correct[:, :k]
        caps.append(panel.sum(-1).max(1).sum(1))
        requests.append(panel.any(1).sum((1, 2)))
    policy = np.stack(caps, 1)
    missed = ~correct.any(1)
    changed = iv[:, 0] != iv[:, 1]
    return {
        "policyCap": policy,
        "requestCap": np.stack(requests, 1),
        "room": policy >= direct_hits[:, None] + 6,
        "directHits": direct_hits,
        "missed": missed.sum((1, 2)),
        "rescued": (missed & direct).sum((1, 2)),
        "sensitivity": np.stack(
            [changed[:, mask].sum(1) for mask in (collision, ~collision)], 1
        ),
    }


def report():
    return {
        "run": 8925,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8913, 8917)],
        "layout": "Post hoc only. Policy and request maxima over soft, hard, neutral, then also reversed soft. Room means policy ceiling reaches single linear +6. Misses by all four and those rescued by single linear. Flip sensitivity on conflicting and agreeing pairs.",
    }, summarize(thin.read(8917), thin.labels())


if __name__ == "__main__":
    data.io.save(data.file(8925, "score"), *report())
