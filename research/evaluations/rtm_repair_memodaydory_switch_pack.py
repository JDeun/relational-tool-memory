"""Bundle only the sparse endpoint worker, excluding observations and scoring."""

import gzip
import io
import sys
import tarfile
from pathlib import Path

from rtm_regex_alert import sha

MODULES = (
    "core",
    "model",
    "ladder_bridge",
    "switch_rows",
    "switch_attention",
    "switch_route",
    "switch_pass",
)


def build(folder):
    names = ["rtm_repair_memodaydory_" + tag + ".py" for tag in MODULES] + [
        "rtm_regex_alert.py"
    ]
    with (
        (folder / "code.tgz").open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=9) as g,
        tarfile.open(mode="w", fileobj=g, format=tarfile.USTAR_FORMAT) as t,
    ):
        for name in names:
            p = Path("research/evaluations") / name
            body = p.read_bytes()
            ent = tarfile.TarInfo(str(p))
            ent.size = len(body)
            t.addfile(ent, io.BytesIO(body))
    with (folder / "files.sha256").open("x") as f:
        for name in ("code.tgz", "heads.npz"):
            print(sha(folder / name), name, sep="  ", file=f)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
