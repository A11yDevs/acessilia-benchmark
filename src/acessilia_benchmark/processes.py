"""Bounded subprocess execution with cleanup of owned process groups."""

import json
import os
import selectors
import shutil
import signal
import struct
import subprocess
import sys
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
    launched: bool = True


@dataclass
class ProcessTiming:
    """Shared with the caller so an interrupted return cannot lose an attempt."""

    seconds: float | None = None
    timed_out: bool = False
    launched: bool = False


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
    pass_fds: tuple[int, ...] = (),
    launch_receipt: Path | None = None,
    launch_token: str | None = None,
) -> ProcessResult:
    validate_timeout(timeout)
    log.parent.mkdir(parents=True, exist_ok=True)
    if timing is None:
        timing = ProcessTiming()
    timing.seconds = None
    timing.timed_out = False
    timing.launched = False
    started = time.perf_counter()
    process = None
    ack_read = None
    ack_write = None
    tracked_launch = launch_receipt is not None or launch_token is not None
    if tracked_launch and (launch_receipt is None or not launch_token):
        raise ValueError("Recibo e token são obrigatórios para lançamento rastreado.")
    receipt_path = Path(launch_receipt).resolve() if launch_receipt is not None else None
    if tracked_launch or on_started is not None:
        if not command:
            raise ValueError("Comando vazio.")
        _validate_executable(command[0], cwd=cwd, env=env)
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped_launch = tracked_launch or on_started is not None
    deadline = started + timeout if wrapped_launch else None
    try:
        with log.open("w", encoding="utf-8") as stream:
            launch_command = command
            launch_fds = tuple(pass_fds)
            if wrapped_launch:
                ack_read, ack_write = os.pipe()
                launch_command = [
                    sys.executable,
                    "-c",
                    _RECEIPT_LAUNCHER,
                    str(deadline),
                    str(receipt_path) if receipt_path is not None else "",
                    launch_token if launch_token is not None else "-",
                    str(ack_write) if ack_write is not None else "-1",
                    json.dumps(command),
                    json.dumps(pass_fds),
                ]
                if ack_write is not None:
                    launch_fds = tuple(dict.fromkeys((*pass_fds, ack_write)))
            with _defer_launch_sigint():
                process = subprocess.Popen(
                    launch_command,
                    cwd=cwd,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    **({"pass_fds": launch_fds} if launch_fds else {}),
                )
            if ack_write is not None:
                os.close(ack_write)
                ack_write = None
            if deadline is None:
                deadline = time.perf_counter() + timeout
            confirmed_launch = (
                _wait_for_receipt(
                    receipt_path if tracked_launch else None,
                    launch_token if tracked_launch else None,
                    deadline,
                    ack_read,
                    timing,
                )
                if wrapped_launch
                else True
            )
            timing.launched = timing.launched or confirmed_launch
            if not confirmed_launch or on_started is None:
                result = _wait_for_result(
                    process, started, deadline, timing, completion_fd=ack_read
                )
            else:
                # The launcher supervises the group during checkpointing.
                on_started()
                result = _wait_for_result(
                    process, started, deadline, timing, cap_seconds=True, completion_fd=ack_read
                )
            result = ProcessResult(
                result.returncode, result.seconds, result.timed_out, timing.launched
            )
        return result
    except BaseException:
        try:
            if process is None:
                raise
            if ack_read is not None and not timing.launched:
                # A launch notification may already be waiting while the
                # supervisor is persisting the receipt.
                os.set_blocking(ack_read, False)
                try:
                    timing.launched = os.read(ack_read, 1) in (b"\x01", b"\x03")
                except BlockingIOError:
                    pass
            returncode = process.poll()
            if returncode in (-signal.SIGALRM, -signal.SIGKILL) and (
                "deadline" in locals() and time.perf_counter() >= deadline
            ):
                timing.timed_out = True
            _kill_and_wait(process)
        except KeyboardInterrupt:
            # A timeout can be interrupted before either killpg or wait completes.
            if process is not None:
                _kill_and_wait(process)
            raise
        raise
    finally:
        if timing.seconds is None and timing.launched:
            completion = _read_completion(ack_read, started, deadline or started + timeout)
            if completion is not None:
                timing.seconds = completion[0]
            elif process is not None:
                timing.seconds = min(time.perf_counter() - started, timeout)
        if ack_read is not None:
            os.close(ack_read)
        if ack_write is not None:
            os.close(ack_write)


def _wait_for_result(
    process: subprocess.Popen,
    started: float,
    deadline: float,
    timing: ProcessTiming,
    *,
    cap_seconds: bool = False,
    completion_fd: int | None = None,
) -> ProcessResult:
    timed_out = False
    try:
        code = process.wait(timeout=max(0.0, deadline - time.perf_counter()))
    except subprocess.TimeoutExpired:
        timing.timed_out = True
        _kill_and_wait(process)
        code = -signal.SIGKILL
        timed_out = True
    completion = _read_completion(completion_fd, started, deadline)
    if completion is not None:
        seconds, child_returncode = completion
        code = child_returncode
        if code < 0:
            _kill_and_wait(process)
        if seconds >= deadline - started:
            timing.timed_out = True
            _kill_and_wait(process)
            code = -signal.SIGKILL
            timed_out = True
    else:
        seconds = time.perf_counter() - started
        if code < 0:
            _kill_and_wait(process)
    if (
        completion is None
        and not timed_out
        and code in (-signal.SIGALRM, -signal.SIGKILL)
        and time.perf_counter() >= deadline
    ):
        timing.timed_out = True
        _kill_and_wait(process)
        code = -signal.SIGKILL
        timed_out = True
    if timing.timed_out and code in (-signal.SIGALRM, -signal.SIGKILL):
        code = -signal.SIGKILL
    if cap_seconds:
        seconds = min(seconds, max(0.0, deadline - started))
    timing.seconds = seconds
    return ProcessResult(code, seconds, timed_out)


def _wait_for_receipt(
    receipt: Path | None,
    token: str | None,
    deadline: float,
    ack_fd: int | None,
    timing: ProcessTiming | None = None,
) -> bool:
    if ack_fd is None:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(ack_fd, selectors.EVENT_READ)
        while True:
            remaining = max(0.0, deadline - time.perf_counter())
            if not selector.select(remaining):
                return False
            with _defer_launch_sigint():
                response = os.read(ack_fd, 1)
                if response == b"\x03" and timing is not None:
                    timing.launched = True
            if response != b"\x03":
                break
    if response not in (b"", b"\x01"):
        return False
    if receipt is not None:
        if not receipt.is_file():
            return False
        if token is None or receipt.read_text(encoding="ascii") != token:
            raise ValueError("Receipt/ACK de lançamento incompatível com o token.")
    return True


def _read_completion(
    completion_fd: int | None, started: float, deadline: float
) -> tuple[float, int] | None:
    if completion_fd is None:
        return None
    frame = bytearray()
    while len(frame) < 13:
        block = os.read(completion_fd, 13 - len(frame))
        if not block:
            break
        frame.extend(block)
    if len(frame) != 13 or frame[0] != 2:
        return None
    finished, returncode = struct.unpack("!di", frame[1:])
    seconds = max(0.0, finished - started)
    return seconds, returncode


def _validate_executable(executable: str, *, cwd: Path | None, env: dict[str, str] | None) -> None:
    path = Path(executable)
    if path.is_absolute() or os.sep in executable:
        candidate_path = path
        if cwd is not None and not candidate_path.is_absolute():
            candidate_path = Path(cwd) / candidate_path
        candidate = str(candidate_path)
    else:
        effective_path = (os.environ if env is None else env).get("PATH", os.defpath)
        if cwd is not None:
            child_cwd = Path(cwd).expanduser()
            if not child_cwd.is_absolute():
                child_cwd = Path.cwd() / child_cwd
            child_cwd = child_cwd.resolve()
            effective_path = os.pathsep.join(
                str((child_cwd / entry).resolve()) if not Path(entry).is_absolute() else entry
                for entry in effective_path.split(os.pathsep)
            )
        candidate = shutil.which(executable, path=effective_path)
    if candidate is not None and not os.path.exists(candidate):
        candidate = None
    if candidate is None:
        raise FileNotFoundError(2, "No such file or directory", executable)
    if not os.access(candidate, os.X_OK):
        raise PermissionError(13, "Permission denied", executable)


_RECEIPT_LAUNCHER = r"""
import errno, json, os, pathlib, resource, signal, struct, subprocess, sys, tempfile, time
deadline = float(sys.argv[1])
receipt = pathlib.Path(sys.argv[2]) if sys.argv[2] else None
token = sys.argv[3]
status_fd = int(sys.argv[4])
command = json.loads(sys.argv[5])
target_fds = tuple(json.loads(sys.argv[6]))
signal.signal(signal.SIGALRM, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
remaining = deadline - time.perf_counter()
if remaining <= 0:
    try:
        os.write(status_fd, b'\x00')
    except BrokenPipeError:
        pass
    os._exit(124)
def timeout_group(signum, frame):
    try:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    except ProcessLookupError:
        os._exit(124)
signal.signal(signal.SIGALRM, timeout_group)
signal.setitimer(signal.ITIMER_REAL, remaining)
def sync_directory(path):
    directory_fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
def remove_receipt():
    if receipt is not None:
        try:
            receipt.unlink()
        except FileNotFoundError:
            return
        sync_directory(receipt.parent)
def write_receipt():
    if receipt is None:
        return
    fd, temporary = tempfile.mkstemp(dir=receipt.parent, prefix='.launch-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(token.encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, receipt)
        sync_directory(receipt.parent)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
def send_status(value):
    try:
        os.write(status_fd, value)
    except BrokenPipeError:
        pass
def can_supervise():
    # Keep a task slot available for the command when RLIMIT_NPROC is tight.
    limit = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    if limit == resource.RLIM_INFINITY or limit >= 65536:
        return True
    try:
        count = 0
        uid = os.getuid()
        for entry in os.scandir('/proc'):
            if not entry.name.isdigit() or entry.stat().st_uid != uid:
                continue
            with open(entry.path + '/status', encoding='ascii') as stream:
                for line in stream:
                    if line.startswith('Threads:'):
                        count += int(line.split()[1])
                        break
        return limit - count >= 2
    except (OSError, ValueError):
        return False
if not can_supervise():
    try:
        write_receipt()
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            remove_receipt()
            send_status(b'\x00')
            os._exit(124)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        os.set_inheritable(status_fd, False)
        os.execvpe(command[0], command, os.environ)
    except OSError:
        remove_receipt()
        send_status(b'\x00')
        os._exit(127)
try:
    child = subprocess.Popen(command, pass_fds=target_fds)
except OSError as error:
    if error.errno != errno.EAGAIN:
        send_status(b'\x00')
        os._exit(127)
    try:
        write_receipt()
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            remove_receipt()
            send_status(b'\x00')
            os._exit(124)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        os.set_inheritable(status_fd, False)
        os.execvpe(command[0], command, os.environ)
    except OSError:
        remove_receipt()
        send_status(b'\x00')
        os._exit(127)
send_status(b'\x03')
try:
    write_receipt()
except OSError:
    try:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    finally:
        os._exit(125)
send_status(b'\x01')
try:
    returncode = child.wait()
    completion = b'\x02' + struct.pack('!di', time.perf_counter(), returncode)
    send_status(completion)
except (BrokenPipeError, OSError):
    pass
os._exit(0)
"""


def _kill_and_wait(process: subprocess.Popen) -> None:
    # The group may outlive its leader, even when wait() set returncode.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
