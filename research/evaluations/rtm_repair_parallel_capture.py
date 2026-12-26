"""Run a matched pair of offline captures under one nonblocking GB10 lock."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

_SUMMARY = "pair-summary.json"


def _rollback(source, target):
    """Only remove a link we published, never a replacement."""
    with suppress(FileNotFoundError):
        if os.path.samestat(source.stat(), target.lstat()):
            target.unlink()


def _publish(folders, payload):
    """Stage both files, then install complete files without replacing any name."""
    with ExitStack() as staged, ExitStack() as rollback:
        links = []
        for folder in folders:
            stream = staged.enter_context(
                NamedTemporaryFile(dir=folder, prefix=".pair-summary-")
            )
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            links.append((Path(stream.name), folder / _SUMMARY))
        for source, target in links:
            os.link(source, target)
            rollback.callback(_rollback, source, target)
        rollback.pop_all()


def _unused(folder):
    out = folder / "out"
    if (
        out.is_symlink()
        or any(out.iterdir())
        or os.path.lexists(folder / "run.log")
        or os.path.lexists(folder / _SUMMARY)
    ):
        raise FileExistsError(f"Job already started or output not empty in {folder}")


def _worker(name, folder, script, checkpoint, lock):
    paths = [str(folder / "input")]
    if name == "qwen" and (folder.parent / "qwen35-runtime").is_dir():
        paths.append(str(folder.parent / "qwen35-runtime"))
    paths.extend(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(paths),
        HF_HUB_OFFLINE="1",
        HF_DEACTIVATE_ASYNC_LOAD="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    start = perf_counter()
    # Pass the lock fd to each interpreter so an interrupted coordinator cannot
    # release the GPU while either inference process is still alive.
    with (folder / "run.log").open("xb") as stream:
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                f"input/{script}",
                name,
                str(checkpoint),
                "input",
                "out",
            ],
            cwd=folder,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            pass_fds=(lock,),
            check=False,
        )
    if result.returncode:
        raise RuntimeError(
            f"{name} failed with exit {result.returncode}, see {folder}/run.log"
        )
    folder = folder / "out"
    pairs = list(folder.glob(f"rtm-autoresearch-*-{name}.json"))
    if len(pairs) != 1 or not all(
        path.is_file() and path.stat().st_size
        for path in (pairs[0], pairs[0].with_suffix(".npz"))
    ):
        raise RuntimeError(f"{name} produced an incomplete capture in {folder}")
    digests = {}
    for path in (pairs[0], pairs[0].with_suffix(".npz")):
        with path.open("rb") as data:
            digests[path.name] = hashlib.file_digest(data, "sha256").hexdigest()
    return {"seconds": perf_counter() - start, "sha256": digests}


def _capture(
    root, script, qwen, gemma, *, qwen_path=None, gemma_path=None, serial=False
):
    """Both job directories must be staged with inputs and unused outputs."""
    started = perf_counter()
    root = Path(root).resolve(strict=True)
    if not re.fullmatch(r"rtm_repair_[a-z0-9_]+_run\.py", script):
        raise ValueError("Expected a repair capture script filename")
    folders = {
        "qwen": Path(qwen).resolve(strict=True),
        "gemma": Path(gemma).resolve(strict=True),
    }
    checkpoints = {
        "qwen": Path(qwen_path or root / "qwen35-checkpoint"),
        "gemma": Path(gemma_path or root / "r671-inputs" / "gemma-e2b"),
    }
    if len(set(folders.values())) != 2 or any(
        d.parent != root for d in folders.values()
    ):
        raise ValueError("Stage distinct jobs directly under the runtime root")
    with (root / "rtm-ordered-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = []
        tasks = {}
        for name, folder in folders.items():
            _unused(folder)
            code.append((folder / "input" / script).read_bytes())
            checkpoint = checkpoints[name].resolve(strict=True)
            tasks[name] = (name, folder, script, checkpoint, lock.fileno())
        if code[0] != code[1]:
            raise ValueError("The two readers must run the same capture script")
        if serial:
            # Recheck staging after the first process, which may run for minutes.
            captures = {}
            for name, args in tasks.items():
                _unused(folders[name])
                if (folders[name] / "input" / script).read_bytes() != code[0]:
                    raise ValueError("Capture script changed after staging")
                captures[name] = _worker(*args)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {
                    name: pool.submit(_worker, *args) for name, args in tasks.items()
                }
                captures = {name: job.result() for name, job in jobs.items()}
        summary = json.dumps(
            {"wallSeconds": perf_counter() - started, "captures": captures},
            sort_keys=True,
        )
        _publish(folders.values(), (summary + "\n").encode("utf-8"))
        return captures, summary


def run(root, script, qwen, gemma, *, qwen_path=None, gemma_path=None, serial=False):
    """Save a summary in both job directories and return the per-model captures."""
    captures, _ = _capture(
        root,
        script,
        qwen,
        gemma,
        qwen_path=qwen_path,
        gemma_path=gemma_path,
        serial=serial,
    )
    return captures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("script")
    parser.add_argument("qwen", type=Path)
    parser.add_argument("gemma", type=Path)
    parser.add_argument("--qwen-path", type=Path)
    parser.add_argument("--gemma-path", type=Path)
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Run Qwen then Gemma under one lock to isolate timing and memory measurements",
    )
    _, summary = _capture(**vars(parser.parse_args()))
    print(summary)
