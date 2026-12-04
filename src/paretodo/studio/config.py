"""Runtime settings for PFGS Studio."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {".venv", ".git", ".temp", "node_modules", "__pycache__", "mlruns"}


def _resolve_tracking_uri(uri: str) -> str:
    """Turn relative sqlite URIs into absolute ones so subprocesses agree on the DB."""
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        rel = uri[len("sqlite:///") :]
        return "sqlite:///" + str(Path(rel).expanduser().resolve())
    return uri


def _workdir() -> Path:
    return Path(os.environ.get("PFGS_STUDIO_DIR", ".temp/studio")).resolve()


def _prefs_file() -> Path:
    return _workdir() / "settings.json"


def _initial_tracking_uri() -> str:
    """Environment variable, else the last store chosen in the UI, else ./mlflow.db."""
    if os.environ.get("PFGS_TRACKING_URI"):
        return _resolve_tracking_uri(os.environ["PFGS_TRACKING_URI"])
    try:
        saved = json.loads(_prefs_file().read_text(encoding="utf-8"))["tracking_uri"]
        path = saved[len("sqlite:///") :] if saved.startswith("sqlite:///") else ""
        if not path or Path(path).exists():
            return saved
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return _resolve_tracking_uri("sqlite:///mlflow.db")


def discover_stores(root: Path | None = None, max_depth: int = 4) -> list[Path]:
    """All ``mlflow.db`` files below ``root`` (the working directory by default)."""
    root = (root or Path.cwd()).resolve()
    found: list[Path] = []

    def walk(folder: Path, depth: int) -> None:
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_file() and entry.name == "mlflow.db":
                found.append(entry)
            elif (
                entry.is_dir()
                and depth < max_depth
                and entry.name not in SKIP_DIRS
                and not entry.name.startswith(".")
            ):
                walk(entry, depth + 1)

    walk(root, 0)
    return found


@dataclass
class Settings:
    """Mutable, process-wide settings."""

    tracking_uri: str = field(default_factory=_initial_tracking_uri)
    workdir: Path = field(default_factory=_workdir)

    def set_tracking_uri(self, uri: str, remember: bool = False) -> None:
        """Change the MLflow tracking URI (optionally remembered across restarts)."""
        self.tracking_uri = _resolve_tracking_uri(uri.strip())
        if remember:
            try:
                self.workdir.mkdir(parents=True, exist_ok=True)
                (self.workdir / "settings.json").write_text(
                    json.dumps({"tracking_uri": self.tracking_uri}), encoding="utf-8"
                )
            except OSError:
                pass

    @property
    def cache_dir(self) -> Path:
        """Directory for downloaded (remote) artifacts."""
        path = self.workdir / "cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def jobs_dir(self) -> Path:
        """Directory for job specs and logs."""
        path = self.workdir / "jobs"
        path.mkdir(parents=True, exist_ok=True)
        return path


SETTINGS = Settings()
