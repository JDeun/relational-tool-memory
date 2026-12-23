"""R9324. Qwen 17th block with previously frozen training and inference paths."""

import sys
from pathlib import Path

import rtm_repair_memodaytransferpair_data as m
from rtm_repair_memodayfreshpair_qwen import capture_panel


def main(path, dest, gemma=False):
    m.fresh.old("q")
    m.fresh.old("g")
    capture_panel(
        path, dest, gemma, m, 9325 if gemma else 9324, m.read(9323), (9269, 9311, 9323)
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
