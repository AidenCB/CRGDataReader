"""Read-only access to the one folder the server was started with.

This module is the security boundary: it is the only place that touches the
file system, and file names arriving here were chosen by an AI agent.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXTENSIONS = (".csv", ".tsv", ".txt", ".cal3")
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_LISTED = 200
MAX_SCANNED = 20_000

_OUTSIDE = "That path is not inside the data folder. Use a name returned by list_data_files."


class DataFolderError(Exception):
    """A refusal whose message is safe to show to the agent."""


class DataFolder:
    def __init__(self, root: str | os.PathLike[str]):
        try:
            self.root = Path(root).expanduser().resolve(strict=True)
        except OSError:
            raise DataFolderError(f"The data folder does not exist: {root}") from None
        if not self.root.is_dir():
            raise DataFolderError(f"The data folder is not a folder: {root}")
        if self.root == Path(self.root.anchor) or self.root == Path.home().resolve():
            raise DataFolderError("Refusing to share a whole disk or home folder. Choose a folder of climate data.")

    def _resolve(self, name: str) -> Tuple[Path, str]:
        """Return the real path and its name relative to the root, or refuse.

        Links are followed *before* the containment check, so neither ``..``
        nor a symlink can reach outside. The check also comes before any test
        for existence, so refusals say nothing about files elsewhere.
        """
        try:
            path = (self.root / name).resolve()
            relative = path.relative_to(self.root)
        except (ValueError, OSError, RuntimeError):
            raise DataFolderError(_OUTSIDE) from None
        if any(part.startswith(".") for part in relative.parts):
            raise DataFolderError("Hidden files are not available.")
        if path.suffix.lower() not in EXTENSIONS:
            raise DataFolderError(f"Only {', '.join(EXTENSIONS)} files can be read.")
        return path, relative.as_posix()

    def read(self, name: str) -> Tuple[str, str, Tuple[int, int]]:
        """Return ``(text, relative_name, version)`` for a data file."""
        path, relative = self._resolve(name)
        # The path is fully resolved, so a link here appeared after the check.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            raise DataFolderError(f"No readable data file named {relative!r}.") from None
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise DataFolderError(f"{relative!r} is not a regular file.")
            data = handle.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise DataFolderError(f"{relative!r} is larger than the {MAX_FILE_BYTES // 1024 ** 2} MB limit.")
        if b"\0" in data:
            raise DataFolderError(f"{relative!r} is not a text file.")
        return data.decode("utf-8-sig", errors="replace"), relative, (info.st_mtime_ns, info.st_size)

    def list(self) -> Dict[str, Any]:
        """List readable data files. Links and hidden folders are skipped."""
        files: List[Dict[str, Any]] = []
        scanned = 0
        for folder, subfolders, names in os.walk(self.root, followlinks=False):
            subfolders[:] = sorted(d for d in subfolders if not d.startswith("."))
            for name in sorted(names):
                scanned += 1
                if scanned > MAX_SCANNED or len(files) >= MAX_LISTED:
                    return {"files": files, "truncated": True}
                path = Path(folder, name)
                if name.startswith(".") or path.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    info = path.lstat()
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    files.append({
                        "file": path.relative_to(self.root).as_posix(),
                        "bytes": info.st_size,
                        "readable": info.st_size <= MAX_FILE_BYTES,
                    })
        return {"files": files, "truncated": False}
