"""R8870. One shared threshold per model, language, method and held-out domain."""

import numpy as np
import rtm_repair_memodaycentered_data as data
import rtm_repair_memodaynotice_data as notice


def calibrate(margins):
    if margins.shape != (2, 64, 8, 2, 4) or not np.isfinite(margins).all():
        raise ValueError("Expected both domains and all report margins")
    x = margins.astype(np.float64).reshape(2, 2, 16, 2, 8, 2, 4)
    offset = np.median(x, axis=(2, 5, 6))[:, ::-1].copy()
    pred = (x > offset[:, :, None, :, :, None, None]).reshape(margins.shape)
    return {"median": offset, "pred": pred.astype(np.int64)}


def report():
    return {
        "run": 8870,
        "registration": data.REG,
        "sources": [data.PINS[8857]],
        "layout": "R8857 prediction layout. Offset by model, held-out domain (everyday or software), language (en or ko), method. Single threshold pooled over both sources on the other domain only.",
    }, calibrate(notice.read(8857)["margins"])


if __name__ == "__main__":
    data.io.save(data.file(8870, "policy"), *report())
