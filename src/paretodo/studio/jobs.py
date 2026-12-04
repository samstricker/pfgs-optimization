"""Background job management for running iterations from the UI."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .config import SETTINGS

TQDM_RE = re.compile(r"Optimization:\s+(\d+)%")
MAX_LOG_LINES = 2000


@dataclass
class Job:
    """State of one background iteration job."""

    job_id: str
    title: str
    spec: dict
    status: str = "queued"  # queued | running | succeeded | failed | cancelled
    stage: str = "Queued"
    progress: float = 0.0
    lines: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    run_id: Optional[str] = None
    error: Optional[str] = None
    returncode: Optional[int] = None
    span: tuple = (40.0, 95.0)  # progress range of the current NSGA-II run

    def public(self, tail: int = 400) -> dict:
        """JSON-serialisable snapshot."""
        data = asdict(self)
        data["lines"] = self.lines[-tail:]
        data["elapsed"] = (self.finished or time.time()) - self.started
        return data


class JobManager:
    """Runs at most one iteration job at a time in a subprocess."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    # -- queries ------------------------------------------------------------
    def get(self, job_id: Optional[str]) -> Optional[Job]:
        """Job by id."""
        if not job_id:
            return None
        return self._jobs.get(job_id)

    def active(self) -> Optional[Job]:
        """Currently running job, if any."""
        for job in self._jobs.values():
            if job.status in ("queued", "running"):
                return job
        return None

    def latest(self) -> Optional[Job]:
        """Most recently started job."""
        if not self._jobs:
            return None
        return max(self._jobs.values(), key=lambda j: j.started)

    def history(self) -> list[Job]:
        """All jobs, newest first."""
        return sorted(self._jobs.values(), key=lambda j: j.started, reverse=True)

    # -- commands -----------------------------------------------------------
    def submit(self, title: str, spec: dict) -> Job:
        """Start a new job; raises RuntimeError if one is active."""
        with self._lock:
            if self.active() is not None:
                raise RuntimeError("Another iteration is already running.")
            job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            job_dir = SETTINGS.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            spec = dict(spec)
            spec.setdefault("tracking_uri", SETTINGS.tracking_uri)
            spec_path = job_dir / "spec.json"
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
            job = Job(job_id=job_id, title=title, spec=spec, status="running")
            job.run_id = spec.get("run_id")
            self._jobs[job_id] = job
        thread = threading.Thread(
            target=self._run, args=(job, spec_path, job_dir), daemon=True
        )
        thread.start()
        return job

    def cancel(self, job_id: str) -> None:
        """Terminate a running job."""
        proc = self._procs.get(job_id)
        job = self._jobs.get(job_id)
        if proc and proc.poll() is None:
            proc.terminate()
            if job:
                job.status = "cancelled"
                job.stage = "Cancelled by operator"

    # -- internals ----------------------------------------------------------
    def _run(self, job: Job, spec_path: Path, job_dir: Path) -> None:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "paretodo.studio.worker",
            "--spec",
            str(spec_path),
        ]
        log_file = (job_dir / "output.log").open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(  # pylint: disable=consider-using-with
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=os.getcwd(),
            )
        except OSError as exc:
            job.status, job.error, job.finished = "failed", str(exc), time.time()
            log_file.close()
            return
        self._procs[job.job_id] = proc
        assert proc.stdout is not None
        buf = b""
        while True:
            chunk = (
                proc.stdout.read1(4096)
                if hasattr(proc.stdout, "read1")
                else proc.stdout.read(1)
            )
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for raw in parts:
                self._handle_line(job, raw.decode("utf-8", "replace"), log_file)
        if buf:
            self._handle_line(job, buf.decode("utf-8", "replace"), log_file)
        proc.wait()
        log_file.close()
        job.returncode = proc.returncode
        job.finished = time.time()
        if job.status == "cancelled":
            return
        if proc.returncode == 0:
            job.status, job.progress, job.stage = "succeeded", 100.0, "Done"
        else:
            job.status = "failed"
            job.stage = "Failed"
            if not job.error:
                job.error = f"Worker exited with code {proc.returncode}"

    def _handle_line(self, job: Job, line: str, log_file) -> None:
        line = line.rstrip()
        if not line:
            return
        match = TQDM_RE.search(line)
        if match:
            pct = int(match.group(1))
            lo, hi = job.span
            job.progress = max(job.progress, lo + (hi - lo) * pct / 100)
            # Keep only one progress line in the console instead of hundreds.
            if job.lines and TQDM_RE.search(job.lines[-1]):
                job.lines[-1] = line
            else:
                job.lines.append(line)
            return
        log_file.write(line + "\n")
        log_file.flush()
        if line.startswith("[STAGE] "):
            job.stage = line[len("[STAGE] ") :]
        elif line.startswith("[PROGRESS] "):
            try:
                job.progress = max(job.progress, float(line.split()[1]))
            except (IndexError, ValueError):
                pass
            return
        elif line.startswith("[SPAN] "):
            try:
                lo, hi = (float(v) for v in line.split()[1:3])
                job.span = (lo, hi)
            except ValueError:
                pass
            return
        elif line.startswith("[RUN_ID] "):
            job.run_id = line.split()[1]
            return
        elif line.startswith("[ERROR] "):
            job.error = line[len("[ERROR] ") :]
        job.lines.append(line)
        if len(job.lines) > MAX_LOG_LINES:
            del job.lines[: len(job.lines) - MAX_LOG_LINES]


JOBS = JobManager()
