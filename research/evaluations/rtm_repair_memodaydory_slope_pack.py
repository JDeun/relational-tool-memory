"""Deterministic, text-only GB10 bundles for the split layer-42 pilot."""

import gzip
import io
import sys
import tarfile
from pathlib import Path

import rtm_regex_alert as archive

MODULES = [
    "core",
    "model",
    "pilot",
    "fit",
    "data",
    "train",
    "read",
    "pair",
    "compact",
    "mistake_run",
    "delta",
    "inner",
    "pulse_model",
    "pulse_run",
    "boundwrite_run",
    "route",
    "routespans",
    "contrast_model",
    "agree_model",
    "isolate_model",
    "isolate_tokens",
    "holdback_model",
    "unit_tokens",
    "unit_run",
    "equal_model",
    "equal_run",
    "formula_tokens",
    "brief_tokens",
    "toggle_model",
    "toggle_run",
    "repeat_run",
    "gap_model",
    "gappath_model",
    "gapdirect_model",
    "divide_run",
    "digit_run",
    "lean_model",
    "recall_model",
    "recall_run",
    "suffix_model",
    "suffix_rss",
    "suffix_phase",
    "relay_model",
    "bridge_model",
    "bridge_run",
    "slope_model",
    "slope_run",
]


def build(folder, panel):
    if panel not in ("train", "dev"):
        raise ValueError("Expected train or dev")
    extra = ["slope_write", "slope_eval"] if panel == "dev" else []
    packages = ["code.tgz", "questions.npz"]
    if extra:
        packages += ["readout.npz", "params.npz"]
    names = ["rtm_repair_memodaydory_" + tag + ".py" for tag in MODULES + extra]
    names.extend(["rtm_regex_alert.py", "rtm_prefix_locks.py"])
    prefix = Path("research/evaluations")
    with (
        (folder / "code.tgz").open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=9) as g,
        tarfile.open(mode="w", fileobj=g, format=tarfile.USTAR_FORMAT) as t,
    ):
        for name in names:
            path = prefix / name
            payload = path.read_bytes()
            entry = tarfile.TarInfo(str(path))
            entry.size = len(payload)
            t.addfile(entry, io.BytesIO(payload))
    with (folder / "files.sha256").open("x") as f:
        for item in packages:
            print(archive.sha(folder / item), item, sep="  ", file=f)


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
