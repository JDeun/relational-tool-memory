"""R7300. New operation pairs for a diagonal hidden-state reader."""

import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "65e7136006f4b136daa87e0b4411cc7807754d0f"
SEEDS = (730001, 730002, 730003)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-grounded-{label}.json"


DEST = file(7300, "data")


def challenge(old):
    import rtm_repair_grounded_tools as tools

    return previous.challenge(old, tools=tools, seeds=SEEDS)


def design(data, hidden):
    import numpy as np

    if (
        hidden.shape[:3] != (128, 2, 5)
        or hidden.ndim != 4
        or hidden.dtype != np.float32
    ):
        raise ValueError("Incomplete hidden states")
    order = data["order"]
    left = data["receipt"][order][:, None, :] * np.array([1, -1])[:, None]
    h = hidden.astype(float)
    den = np.linalg.norm(h, axis=-1, keepdims=True)
    if not (den > 0).all():
        raise ValueError("Invalid markers")
    h = h / den
    rows = []
    for i in (0, 1):
        signs = left * ((order % 2) == i)[:, None, :]
        if not ((abs(signs).sum(2) == 2) & (signs.sum(2) == 0)).all():
            raise ValueError("Invalid contrast")
        span = (h[:, :, :4] * signs[..., None]).sum(2)
        center = (h[:, :, :4] * abs(signs[..., None])).sum(2) / 2
        z = (h[:, :, 4] - center) * span
        length = np.linalg.norm(z, axis=-1, keepdims=True)
        rows.append(np.divide(z, length, out=np.zeros_like(z), where=length > 1e-12))
    return np.stack(rows, 2)


def fit(panels):
    import numpy as np

    x = []
    y = []
    for data, hidden in panels:
        feature = design(data, hidden)
        target = (1 - 2 * data["index"][:, 2].astype(int))[:, None] * np.array([1, -1])
        x.append(feature.reshape(-1, feature.shape[-1]))
        y.append(np.repeat(target, 2, axis=1).ravel())
    a = np.vstack(x)
    b = np.concatenate(y)
    gram = a.T @ a
    return np.linalg.solve(gram + 8 * np.eye(len(gram)), a.T @ b)


def report():
    import rtm_repair_spancheck_policy as old

    data = challenge(old.prior.load_data()[-1])
    for j, name in enumerate(MODELS):
        data["reader" + name] = fit(old.panels(j))
    return {
        "run": 7300,
        "registration": REG,
        "sources": [PINS[n] for n in old.SOURCES],
        "seeds": SEEDS,
        "layout": "Two readers learned on 640 past requests, 2560 rows each. Fresh 128 requests and 32 past inputs from eight new pairs. No new tool labels enter training.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
