"""Post-hoc R8309/8312 localization. No refitting or extra acceptance tests."""

import numpy as np
import rtm_repair_memowritepool_policy as h

p, io, PINS = h.p, h.io, h.PINS


def describe():
    gate = io.load(h.h.DEST, PINS[8308])
    act = io.load(h.DEST, PINS[8311])
    truth = io.load(p.p.file(8276, "score"), PINS[8276])
    z = io.load(p.file(8309, "score"), PINS[8309])
    results = io.load(h.file(8312, "score"), PINS[8312])
    ix = z["ix"]
    i = np.arange(128)
    for j, name in enumerate(p.MODELS):
        access = gate["access"][j, ix] >= 0
        valid = access[..., 1] & ~access[..., 0]
        scores = gate["scores"][j, ix]
        scope = gate["scope"][j, ix]
        current_first = np.broadcast_to(np.arange(2)[None, :, None] == 0, ix.shape)
        permit = np.broadcast_to(np.arange(2)[None, None, :] == 1, ix.shape)
        permits_first = current_first == permit
        ref = (scores[..., 0] > 0) != current_first
        intent = (scores[..., 1] > 0) != permits_first
        print(
            name,
            "scope rejected, zero scores, referent only, intent only, both",
            (~scope).sum(),
            (scores == 0).sum(),
            (ref & ~intent).sum(),
            (~ref & intent).sum(),
            (ref & intent).sum(),
        )
        for lang in (0, 1):
            for t in range(12):
                sel = (z["language"] == lang) & (z["template"] == t)
                misses = (access[sel] != permit[sel]).sum(0)
                if misses.any():
                    print(
                        "language,template",
                        lang,
                        t,
                        "n",
                        sel.sum(),
                        "misses [order][deny,allow]",
                        misses.tolist(),
                    )
        reply = truth["reply"][j]
        target = truth["target"][i, act["position"][j]]
        direct = act["direct"][j, i, reply]
        out = act["actions"][j, ix[:, :, 1], reply[:, None]]
        combined = np.concatenate([out, np.repeat(direct[:, None], 2, 1)], 2)
        good = (combined == target[:, None, None]) & valid[:, :, None]
        np.testing.assert_array_equal(good.sum((0, 1)), results["joint"][j])
        for a, b, label in [
            (0, 11, "pool vs row16"),
            (2, 8, "winner vs sum16"),
            (2, 11, "winner vs row16"),
        ]:
            print(
                label,
                "wins/losses/ties on correct pairs",
                int((good[..., a] & ~good[..., b]).sum()),
                int((~good[..., a] & good[..., b]).sum()),
                int(((combined[..., a] == combined[..., b]) & valid).sum()),
            )
        enabled = access[..., 1]
        winner = act["actions"][j, ix[:, :, 1], :, 2]
        summed = act["direct"][j, :, :, 4]
        different = winner != summed[:, None, :]
        print(
            "admitted permitted reads, mismatches vs sum16 across both branches",
            enabled.sum(),
            different[enabled].sum(),
        )
        revoked = act["actions"][j, ix[:, :, 0], reply[:, None]]
        print(
            "revoked binary action changes vs off, pool/slot/winner",
            (revoked[:, :, :3] != revoked[:, :, 3:]).sum((0, 1)),
        )


if __name__ == "__main__":
    describe()
