"""Native "open file" dialog for the locally running Studio.

The Studio server runs on the operator's machine, so it can show the OS file
dialog and hand back a real path (a browser upload only gives the contents).
macOS uses AppleScript; elsewhere tkinter is run in a subprocess so it never
touches the server's threads.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

TIMEOUT = 600  # seconds the dialog may stay open

_TK_SCRIPT = """
import sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
kind = sys.argv[3]
if kind == "<folder>":
    path = filedialog.askdirectory(title=sys.argv[1], initialdir=sys.argv[2] or None)
else:
    types = [(kind.upper() + " files", "*." + kind), ("All files", "*.*")] if kind else []
    path = filedialog.askopenfilename(title=sys.argv[1],
                                      initialdir=sys.argv[2] or None, filetypes=types)
print(path or "", end="")
"""
FOLDER = "<folder>"


class PickerUnavailable(RuntimeError):
    """No native dialog could be shown (e.g. headless or remote server)."""


def _apple_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def pick_folder(
    title: str = "Choose a folder", start: Optional[str] = None
) -> Optional[str]:
    """Show the OS folder dialog; return the chosen folder or None if cancelled."""
    path = pick_file(title, start, FOLDER)
    return path.rstrip("/") or "/" if path else None


def _start_folder(start: Optional[str]) -> str:
    """Nearest existing folder of ``start`` (or the working directory)."""
    if start:
        p = Path(start).expanduser()
        while not p.exists() and p != p.parent:
            p = p.parent
        p = p if p.is_dir() else p.parent
        if p.exists():
            return str(p.resolve())
    return str(Path.cwd())


def pick_file(
    title: str = "Choose a file",
    start: Optional[str] = None,
    extension: str = "",
) -> Optional[str]:
    """Show the OS file dialog; return the chosen path or None if cancelled.

    ``extension == FOLDER`` asks for a folder instead. Raises
    ``PickerUnavailable`` when no dialog can be shown.
    """
    folder = _start_folder(start)
    if sys.platform == "darwin":
        what = "folder" if extension == FOLDER else "file"
        script = f"POSIX path of (choose {what} with prompt {_apple_string(title)}"
        script += f" default location (POSIX file {_apple_string(folder)}))"
        try:
            res = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PickerUnavailable(str(exc)) from exc
        if res.returncode != 0:
            if "-128" in res.stderr:  # user cancelled
                return None
            raise PickerUnavailable(res.stderr.strip() or "osascript failed")
        return res.stdout.strip() or None
    try:
        res = subprocess.run(
            [sys.executable, "-c", _TK_SCRIPT, title, folder, extension],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PickerUnavailable(str(exc)) from exc
    if res.returncode != 0:
        lines = res.stderr.strip().splitlines()
        raise PickerUnavailable(lines[-1] if lines else "tkinter dialog failed")
    return res.stdout.strip() or None
