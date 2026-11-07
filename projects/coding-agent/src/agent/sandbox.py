"""Workspace confinement and trash. Every path the model gives goes through Workspace.resolve."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

TRASH_DIR = ".agent-trash"


class ToolError(Exception):
    """A problem the model should be told about (bad path, no match, ...)."""


class Workspace:
    def __init__(self, root: str | os.PathLike):
        p = Path(root)
        p.mkdir(parents=True, exist_ok=True)
        self.root = Path(os.path.realpath(p))

    def _inside(self, real: str) -> bool:
        root = str(self.root)
        return real == root or real.startswith(root + os.sep)

    def resolve(self, path: str, *, follow_final: bool = True) -> Path:
        """Return the real absolute path of `path`, which must lie inside the workspace.

        Rejects NUL bytes, `..` escapes, absolute paths outside the workspace and symlinks that
        point outside. With follow_final=False the last component is not dereferenced (used for
        deleting a symlink itself); its parent must still resolve inside.
        """
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path must be a non-empty string")
        if "\0" in path:
            raise ToolError("path contains a NUL byte")
        p = Path(path)
        full = p if p.is_absolute() else self.root / p
        if follow_final:
            real = os.path.realpath(full)
        else:
            real = os.path.join(os.path.realpath(full.parent), full.name)
        if not self._inside(real):
            raise ToolError(f"path '{path}' is outside the workspace; use paths relative to the workspace root")
        return Path(real)

    def rel(self, real: Path) -> str:
        r = os.path.relpath(real, self.root)
        return "." if r == "." else r

    def in_trash(self, real: Path) -> bool:
        return self.rel(real).split(os.sep)[0] == TRASH_DIR

    def guard_writable(self, real: Path) -> None:
        if real == self.root:
            raise ToolError("cannot modify the workspace root itself")
        if self.in_trash(real):
            raise ToolError(f"{TRASH_DIR}/ is managed by the agent and cannot be modified")

    def _trash_dest(self, real: Path) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = self.root / TRASH_DIR / stamp / self.rel(real)
        n = 1
        while dest.exists() or dest.is_symlink():  # same-second collision
            dest = self.root / TRASH_DIR / f"{stamp}-{n}" / self.rel(real)
            n += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    def trash(self, real: Path) -> Path:
        """Move a file (or symlink) into .agent-trash/<timestamp>/<relative path>. Returns the new location."""
        self.guard_writable(real)
        dest = self._trash_dest(real)
        shutil.move(str(real), str(dest))
        return dest

    def backup(self, real: Path) -> Path:
        """Copy a file into the trash (used before an in-place edit)."""
        self.guard_writable(real)
        dest = self._trash_dest(real)
        shutil.copy2(real, dest)
        return dest
