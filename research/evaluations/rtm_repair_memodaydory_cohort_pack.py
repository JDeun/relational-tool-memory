"""Reproducible text-only input bundle for archived panel measurements."""

import gzip
import io
import sys
import tarfile
from pathlib import Path

import rtm_regex_alert as archive
from rtm_repair_memodaydory_cohort_collect import QUESTIONS, text_only
from rtm_repair_memodaydory_site_pack import EXTRA
from rtm_repair_memodaydory_slope_pack import MODULES


def build(folder):
    for panel, digest in QUESTIONS.items():
        text_only(folder / (panel + ".npz"), digest)
    names = [
        "rtm_repair_memodaydory_" + tag + ".py"
        for tag in [*MODULES, *EXTRA, "cohort_collect"]
        if tag != "site_run"
    ]
    names.extend(["rtm_regex_alert.py", "rtm_prefix_locks.py"])
    with (
        (folder / "code.tgz").open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=9) as g,
        tarfile.open(mode="w", fileobj=g, format=tarfile.USTAR_FORMAT) as t,
    ):
        for name in names:
            path = Path("research/evaluations") / name
            payload = path.read_bytes()
            entry = tarfile.TarInfo(str(path))
            entry.size = len(payload)
            t.addfile(entry, io.BytesIO(payload))
    with (folder / "files.sha256").open("x") as manifest:
        for name in ["code.tgz", *(panel + ".npz" for panel in QUESTIONS)]:
            print(archive.sha(folder / name), name, sep="  ", file=manifest)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
