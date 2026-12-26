"""R8884–86. Bound the effect of repairing tool choice before reading reports."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "59079bf66f4132d9ba7a738e0ae52e74b90501f6"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8884, 8887) or label != NAMES[n - 8884]:
        raise ValueError("Invalid proofread study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayproofread-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8884]), PINS[n])


def responses():
    """Reconstruct both source interventions, including separate rebuilt states."""
    import numpy as np
    import rtm_repair_memodaybulletin_data as bulletin
    import rtm_repair_memodayridgegate_data as trained
    from rtm_repair_memodayridgegate_fit import features

    fixed = bulletin.read(8877)
    fit = trained.read(8880)
    lang = np.arange(64) % 2
    pred = []
    rebuild = []
    for model, n in enumerate((8875, 8876)):
        raw = bulletin.read(n)
        mean, scale, one = [fit[key][model, lang] for key in ("mean", "scale", "one")]
        x = (features(raw) - mean[:, :, None, None, :]) / scale[:, :, None, None, :]
        pred.append(np.einsum("pmasf,pmf->pmas", x, one) > 0)
        rebuilt = raw["scores"][:, 5:7].astype(np.float64).reshape(64, 2, 4, 4)
        z = (rebuilt - mean[:, 2, None, None, :]) / scale[:, 2, None, None, :]
        rebuild.append(np.einsum("pasf,pf->pas", z, one[:, 2]) > 0)
    return {
        "pred": np.stack([fixed["pred"][:, :, :4], np.stack(pred)], axis=1),
        "rebuild": np.stack([fixed["rebuild"], np.stack(rebuild)], axis=1),
    }
