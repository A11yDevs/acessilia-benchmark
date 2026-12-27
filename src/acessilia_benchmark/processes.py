"""Bounded subprocess execution with cleanup of owned process groups."""

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    seconds: float
    timed_out: bool = False


@dataclass
class ProcessTiming:
    """Shared with the caller so an interrupted return cannot lose an attempt."""

    seconds: float | None = None


def git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()


def validate_timeout(timeout: float) -> None:
    if not 0 < timeout < float("inf"):
        raise ValueError("Timeout deve ser positivo e finito.")


@contextmanager
def _defer_launch_sigint():
    """Deliver Ctrl+C once Popen has either failed or handed us the child."""
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(previous):
        yield
        return

    # A signal mask would be inherited by the child. Only defer the parent's
    # Python handler, and restore it before waiting or propagating an error.
    pending = None

    def defer(signum, frame):
        nonlocal pending
        pending = (signum, frame)

    try:
        signal.signal(signal.SIGINT, defer)
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending is not None:
            previous(*pending)


def run_logged(
    command: list[str],
    log: Path,
    *,
    timeout: float,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timing: ProcessTiming | None = None,
    on_started: Callable[[], None] | None = None,
) -> ProcessResult:
    validate_timeout(timeout)
    log.parent.mkdir(parents=True, exist_ok=True)
    if timing is None:
        timing = ProcessTiming()
    timing.seconds = None
    started = time.perf_counter()
    process = None
    try:
        with log.open("w", encoding="utf-8") as stream:
            with _defer_launch_sigint():
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if on_started is not None:
                on_started()
            code = process.wait(timeout=timeout)
        timing.seconds = time.perf_counter() - started
        return ProcessResult(code, timing.seconds)
    except BaseException as error:
        try:
            if process is None:
                raise
            _kill_and_wait(process)
        except KeyboardInterrupt:
            # A timeout can be interrupted before either killpg or wait completes.
            if process is not None:
                _kill_and_wait(process)
            raise
        if not isinstance(error, subprocess.TimeoutExpired):
            raise
        timing.seconds = time.perf_counter() - started
        return ProcessResult(process.returncode, timing.seconds, True)
    finally:
        if process is not None and timing.seconds is None:
            timing.seconds = time.perf_counter() - started


def _kill_and_wait(process: subprocess.Popen) -> None:
    # The group may outlive its leader, even when wait() set returncode.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
