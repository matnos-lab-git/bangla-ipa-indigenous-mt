"""Power-cut-safe writes for small files (no PyTorch needed).

atomic_write_text: write to <name>.tmp, fsync, then rename over the target. A cut leaves
either the old file or the new one, never a half-written one.
append_line_durable: append one line and force it to disk (results tables, logs).
"""
import os
from pathlib import Path


def fsync_dir(path: Path):
    """Make a rename durable on Linux. Windows cannot fsync a folder; NTFS journals renames."""
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def append_line_durable(path, line: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line.rstrip("\n") + "\n")
        f.flush()
        os.fsync(f.fileno())
