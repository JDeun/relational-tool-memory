"""R1116. Accept only the immutable R993 weights and observation-only replay."""

import rtm_cause_mixture_fit as fit
import torch

write = fit.train.write
HELD = "b655a8e36b005ec8091c7ae622a5026fdb0f53f3b538c3be315ebc616fd8a4fb"
TRAINING = "c11c61e2e1edbd8a3f9cf61ec86763432a69469fff1599f6af193cae63faf6ea"
FROZEN = {
    "olmo-1b": "56c50010f4f0886a1f1123367c0e93ae8f0e98e6a39c1ad3531d97b64e3364f8",
    "qwen-2b": "c8629aa37d22292730dd6a4667b48816c35a2e8bc594e4605ec348cf0cfceff1",
    "gemma-e2b": "61c6bde5985c30967528d340b1628490793fb61df0a873e440bbac620a0b8227",
}


def verify(data):
    assert set(data) == {"run", "sets", "source", "bridges"} and data["run"] == 1116
    assert [r["version"] for r in data["sets"]] == list(range(1116, 1124))
    assert all(set(r) == {"version", "before", "x"} for r in data["sets"])
    assert write.projection.digest(data) == HELD
    return HELD


def frozen(args, device):
    assert write.hidden.sha256_file(args.trained) == FROZEN[args.model]
    trained = write.fresh.read(args.trained)
    assert trained["run"] == 993 and trained["inputs"] == TRAINING
    assert trained["model"] == args.model and trained[
        "report"
    ] == write.hidden.sha256_file(args.report)
    assert len(trained["loss"]) == 64
    w = torch.tensor(trained["matrix"], device=device, dtype=torch.float32)
    assert w.shape == (8, 8) and w.isfinite().all() and w.norm() > 0
    assert w.cpu().tolist() == trained["matrix"] and not w.requires_grad
    return w
