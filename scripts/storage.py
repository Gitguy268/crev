from pathlib import Path
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/Volumes") / "SDrive"


def preflight(size=0):
    if not os.path.ismount(DRIVE) or not os.access(DRIVE, os.W_OK) or ROOT.parent != DRIVE:
        raise SystemExit("Expected a writable SDrive mount and a project at its root")
    if size < 0 or shutil.disk_usage(DRIVE).free < 25_000_000_000 + size:
        raise SystemExit("Insufficient space to preserve the 25 GB reserve")


def save(path, data):
    path = ROOT / path
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("Output outside project")
    preflight(len(data))
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    preflight()
    tmp.replace(path)
