"""R8881. Frozen readers and reliability, no new report labels or feedback."""

import numpy as np
import rtm_repair_memodaybulletin_data as live
import rtm_repair_memodayridgegate_data as data
from rtm_repair_memodayridgegate_fit import features, group


def predict(raw, choice, w, fit):
    idx = np.arange(64)
    lang = idx % 2
    x = (features(raw) - fit["mean"][lang, :, None, None, :]) / fit["scale"][
        lang, :, None, None, :
    ]
    pair = np.concatenate([x, x[:, :, ::-1]], axis=-1)
    one = np.einsum("pmasf,pmf->pmas", x, fit["one"][lang])
    both = np.einsum("pmasf,pmf->pmas", pair, fit["dual"][lang])
    own = both[idx, :, choice]
    alt = both[idx, :, 1 - choice]
    prob = w[:, None, None]
    return np.stack(
        [one[idx, :, choice], own, prob * own + (1 - prob) * alt, (own + alt) / 2],
        axis=1,
    )


def report():
    fit = data.read(8880)
    g = group(live.read(8873))
    bit = live.read(8874)["choice"]
    w = fit["weight"][g]
    values = np.stack(
        [
            predict(
                live.read(n),
                bit,
                w,
                {k: fit[k][i] for k in ("mean", "scale", "one", "dual")},
            )
            for i, n in enumerate((8875, 8876))
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("Non-finite prediction")
    return {
        "run": 8881,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8873, 8874, 8875, 8876, 8880)],
        "layout": "Model, policy, one selected/dual selected/dual reliability/dual half, direct/off/internal/explicit, request. w is prior probability that the chosen tool is correct.",
    }, {"values": values, "pred": (values > 0).astype(np.int64), "group": g, "w": w}


if __name__ == "__main__":
    data.io.save(data.file(8881, "policy"), *report())
