"""R7005. Independently fit the old captures and audit the new transfer panel."""

import numpy as np
import rtm_repair_glass_verify as glass
import rtm_repair_transferpanel_data as src
import rtm_repair_transferpanel_tools as tools
from rtm_repair_transferpanel_en import EN
from rtm_repair_transferpanel_ko import KO

io, PINS = src.io, src.PINS
DEST = src.file(7005, "verify")


def disjoint(old, data):
    """Exclude reuse of a calibration question, probe input or probe result."""
    for field in ("inputs", "outputs"):
        if np.isin(data[field], old[field]).any():
            raise ValueError(f"Overlapping calibration {field}")
    queries = {s.splitlines()[2] for s in old["route"].ravel()}
    if any(s.splitlines()[2] in queries for s in data["route"].ravel()):
        raise ValueError("Repeated calibration question")


def contrast(raw):
    plane = glass.paired.read(raw, "sharedPlane", (1024, 2)).reshape(64, 2, 2, 2, 2, 2)
    return (plane - plane[:, ::-1, ::-1, ::-1]) / 2


def fit(raw):
    """Solve the ridge problem on both displays by augmented least squares."""
    x = contrast(raw).reshape(1024, 2)
    _, _, _, pos, z = np.unravel_index(np.arange(1024), (64, 2, 2, 2, 2))
    y = (2 * pos - 1)[:, None] * np.column_stack([np.ones(1024), 2 * z - 1])
    rms = np.linalg.norm(x, axis=0) / np.sqrt(len(x))
    if not np.isfinite(rms).all() or not (rms > 0).all():
        raise ValueError("Invalid calibration column")
    augmented = np.vstack([x / rms, np.sqrt(0.01 * len(x)) * np.eye(2)])
    labels = np.vstack([y, np.zeros((2, 2))])
    return np.linalg.lstsq(augmented, labels, rcond=None)[0] / rms[:, None]


def decode(raw, grid, routes):
    """Keep the shared role and use only the transferred signs for method 15."""
    choice, role, bits = glass.decode(raw, grid, routes)
    projected = np.sign(contrast(raw) @ raw["transfer"])
    order, strong, pos, ticket, z = np.indices(glass.paired.PANEL)
    display = np.where(order == strong, pos, 1 - pos)
    extra = np.empty_like(bits[1])
    for g, h in enumerate(grid):
        reaction = 1 - z if h < 0 else z
        extra[g] = projected[ticket, order, display, pos, reaction]
        if h < 0:
            extra[g, ..., 1] *= -1
    picked = glass.paired.decide(
        grid[:, None, None, None, None, None], 2 * display - 1, role[1], extra
    )
    return (
        np.concatenate([choice, picked[None]]),
        np.concatenate([role, role[1:2]]),
        np.concatenate([bits, extra[None]]),
    )


def physical(raw, choice, role):
    return glass.physical(
        raw, choice, role, mode="shared", reader=15, weights=raw["transfer"]
    )


def verify(data, count, controls, training, captures, policy, score):
    weights = np.stack([fit(raw) for raw in training])
    stored = glass.paired.read(data, "weights", (2, 2, 2))
    # As in R6999, raw slopes are inversely proportional to signal strength.
    scale = np.maximum(1, abs(weights).max((1, 2)))
    error = abs(stored - weights).max((1, 2)) / scale
    if not np.isfinite(error).all() or error.max() > 1e-12:
        raise ValueError("Incorrect transfer weights")
    rows = []
    for raw, w, saved in zip(captures, weights, stored, strict=True):
        x = contrast(raw)
        if not np.array_equal(np.sign(x @ w), np.sign(x @ saved)):
            raise ValueError("Transfer signs depend on solver precision")
        rows.append({**raw, "transfer": w})
    result = glass.verify(
        data,
        count,
        controls,
        rows,
        policy,
        score,
        EN=EN,
        KO=KO,
        tools=tools,
        decode=decode,
        physical=physical,
    )
    result["weightRelativeError"] = error
    result["maxError"] = np.asarray(max(result["maxError"], error.max()))
    return result


def report():
    data = io.load(src.DEST, PINS[7000])
    disjoint(io.load(glass.src.DEST, PINS[6988]), data)
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    controls = io.load(glass.live.src.file(6985, "policy"), PINS[6985])
    training, captures = [], []
    for j, name in enumerate(("qwen", "gemma")):
        training.append(io.load(glass.src.file(6989 + j, name), PINS[6989 + j]))
        raw = io.load(src.file(7001 + j, name), PINS[7001 + j])
        unit = io.load(glass.status.file(6899 + j, name), PINS[6899 + j])["unit"]
        glass.geometry(raw, unit, glass.status.SCALE[j])
        captures.append(raw)
    policy = io.load(src.file(7003, "policy"), PINS[7003])
    score = io.load(src.file(7004, "score"), PINS[7004])
    return {
        "run": 7005,
        "registration": src.REG,
        "sources": [
            PINS[n]
            for n in (
                6899,
                6900,
                6926,
                6985,
                6988,
                6989,
                6990,
                7000,
                7001,
                7002,
                7003,
                7004,
            )
        ],
        "layout": "Reconstruct the old shared-axis fit via augmented least squares. Weight error is relative to the largest absolute slope per model with a floor of one. Audit all decisions and ticket rates as in R6993. Drift compares physical shared-axis corrections with the table. Restored reports correction separately from numerical consistency.",
    }, verify(data, count, controls, training, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
