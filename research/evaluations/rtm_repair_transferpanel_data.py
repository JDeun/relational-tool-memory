"""R7000. Freeze cross-tool readout weights and fresh transfer requests."""

import numpy as np
import rtm_repair_glass_data as previous

io, PINS, MODELS = previous.io, previous.PINS, previous.MODELS
SEED = 700007
REG = "b0c9186d677018cd098b3e96af768f7a6bd8bc41"
METHODS = (*previous.METHODS, "signedTransfer")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-transferpanel-{label}.json"


DEST = file(7000, "data")


def keys():
    return previous.parent.base.keys(SEED)


def paired(plane):
    if plane.shape != (1024, 2) or not np.isfinite(plane).all():
        raise ValueError("Incomplete shared-plane measurements")
    x = plane.astype(float)
    return (x - x[np.arange(len(x)) ^ 14]) / 2


def weights():
    import rtm_repair_glassfit_policy as fit

    _, u, z = fit.prior.read.layer.rows(64).T
    target = np.column_stack([u, u * z]).astype(float)
    values = []
    for n, model in enumerate(MODELS, 6989):
        raw = io.load(previous.file(n, model), PINS[n])
        values.append(fit.fit(paired(raw["sharedPlane"]), target))
    return np.stack(values)


def report():
    import rtm_repair_transferpanel_tools as tools
    from rtm_repair_transferpanel_en import EN
    from rtm_repair_transferpanel_ko import KO

    coef = weights()
    meta, raw = previous.build(EN, KO, tools, SEED)
    old = io.load(previous.DEST, PINS[6988])
    for k in ("inputs", "outputs"):
        if set(old[k].ravel()) & set(raw[k].ravel()):
            raise ValueError("Overlap with calibration probes")
    old_text = {s.splitlines()[2] for s in old["route"].ravel()}
    if any(s.splitlines()[2] in old_text for s in raw["route"].ravel()):
        raise ValueError("Overlap with calibration prompts")
    raw["weights"] = coef
    meta.update(
        run=7000,
        registration=REG,
        methods=METHODS,
        sources=[*meta["sources"], *(PINS[n] for n in (6988, 6989, 6990))],
        layout="R6988 format for new operations. Fixed weights by model, shared coordinate and signed target, fitted only on R6989/90. No setting or identity labels.",
    )
    return meta, raw


if __name__ == "__main__":
    io.save(DEST, *report())
